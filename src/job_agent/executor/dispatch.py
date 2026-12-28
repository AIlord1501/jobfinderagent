"""dispatch_ready logic for Graph A: routes an approved job to the email or ATS executor.

Graph A (Milestone 3) calls `dispatch_ready_node` from its `dispatch_ready` node after the
interrupt() HITL gate has produced `approved=True`.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from job_agent.db.dedup import in_cooldown
from job_agent.db.models import Application, Job, RawOpportunity
from job_agent.executor.ats_filler import ATSFiller, FillResult
from job_agent.executor.email_outreach import create_gmail_draft, default_cover_note
from job_agent.schemas import MasterProfile


@dataclass
class DispatchDeps:
    profile: MasterProfile
    sessionmaker: async_sessionmaker[AsyncSession]
    filler: ATSFiller
    gmail_service: Any | None = None


async def dispatch_application(deps: DispatchDeps, job_id: uuid.UUID, *, resume_path: str,
                               cover_note: str | None = None, dry_run: bool = True,
                               approved: bool = False, apply_url: str | None = None,
                               ats: str | None = None) -> dict[str, Any]:
    async with deps.sessionmaker() as session:
        job = await session.get(Job, job_id)
        if job is None:
            return {"status": "error", "reason": "job not found"}
        if await in_cooldown(session, job.company_norm, job.title_norm, exclude_job_id=job.id):
            return {"status": "skipped", "reason": "90-day cooldown"}
        url = apply_url or (await session.execute(
            select(RawOpportunity.url).where(RawOpportunity.id == job.raw_id))).scalar_one_or_none()
        app = Application(job_id=job.id, resume_path=resume_path, cover_note=cover_note, status="draft")
        session.add(app)
        await session.flush()
        out: dict[str, Any]

        if job.apply_type == "email":
            if not job.contact_target:
                app.status, out = "needs_human", {"status": "needs_human", "reason": "no contact email"}
            else:
                note = cover_note or default_cover_note(deps.profile, job.company_norm, job.title_norm)
                app.cover_note = note
                if dry_run or deps.gmail_service is None:
                    app.status = "dry_run"
                    out = {"status": "dry_run_draft", "reason": "dry-run or Gmail not configured; no draft created"}
                else:
                    d = await create_gmail_draft(
                        deps.gmail_service, to=job.contact_target,
                        subject=f"Application: {job.title_norm} - {deps.profile.identity.full_name}",
                        body=note, attachment=resume_path)
                    app.status, app.gmail_thread_id = "draft_created", d["thread_id"] or None
                    out = {"status": "draft_created", **d}
        else:
            if not url:
                app.status, out = "needs_human", {"status": "needs_human", "reason": "no apply URL"}
            else:
                r: FillResult = await deps.filler.fill(url, ats, resume_path, str(job.id), dry_run=dry_run, approved=approved)
                app.screenshot_path = r.screenshot_path
                app.status = {"dry_run_filled": "dry_run", "submitted": "submitted",
                              "needs_human": "needs_human", "cap_reached": "draft"}[r.status]
                if r.status == "submitted":
                    app.submitted_at = datetime.now(timezone.utc)
                out = {"status": r.status, "reason": r.reason, "screenshot_path": r.screenshot_path,
                       "fields_filled": r.fields_filled}
        await session.commit()
        out["application_id"] = str(app.id)
        return out


async def dispatch_ready_node(state: dict[str, Any], deps: DispatchDeps) -> dict[str, Any]:
    """LangGraph node body. `state` needs job_id, resume_path, approved; optional cover_note, dry_run, ats (override)."""
    if not state.get("approved"):
        return {"dispatch": {"status": "skipped", "reason": "not approved"}}
    res = await dispatch_application(
        deps, uuid.UUID(str(state["job_id"])), resume_path=state["resume_path"],
        cover_note=state.get("cover_note"), dry_run=state.get("dry_run", False), approved=True,
        ats=state.get("ats"))
    return {"dispatch": res}
