"""LangGraph Graph A (skeleton): hard_filter -> score_job -> tailor_docs -> hitl_approval -> dispatch_ready.

* Bounded, acyclic graph (no free-roaming ReAct loops); state persisted by the Postgres checkpointer.
* `hitl_approval` calls `interrupt()`: the thread pauses in Postgres until resumed with
  Command(resume={"action": "approve"|"skip", "cover_note": optional edited note}).
* score/tailor are pluggable (`GraphDeps.score_fn` / `tailor_fn`); the defaults are deterministic
  placeholders until the Milestone 3 LLM scorer, tailoring planner and resume builder land.
  Nothing here lets an LLM write profile facts.
"""
from __future__ import annotations

import re
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from job_agent.config import Settings, get_settings
from job_agent.db.dedup import in_cooldown
from job_agent.db.models import Job
from job_agent.executor.dispatch import DispatchDeps, dispatch_ready_node
from job_agent.pipeline.prefilter import prefilter_job
from job_agent.schemas import FitRubric, MasterProfile, NormalizedJob


class GraphState(TypedDict, total=False):
    job_id: str
    dry_run: bool
    ats: str | None
    fit_score: int
    rubric: dict[str, Any]
    resume_path: str
    cover_note: str | None
    approved: bool
    reason: str
    dispatch: dict[str, Any]
    outcome: str


ScoreFn = Callable[[Job, MasterProfile], Awaitable[FitRubric]]
TailorFn = Callable[[Job, MasterProfile], Awaitable[tuple[str, str | None]]]


async def heuristic_score(job: Job, profile: MasterProfile) -> FitRubric:
    """Placeholder scorer: share of the profile's verified skills/tags mentioned in the JD."""
    skills = {t.lower() for p in profile.projects for t in p.tech_stack}
    skills |= {t.lower() for p in profile.projects for b in p.bullets for t in b.tags}
    text = f"{job.title_norm} {job.jd_text}".lower()
    hit = sorted(s for s in skills if re.search(rf"\b{re.escape(s)}\b", text))
    pct = min(100, round(100 * len(hit) / max(1, min(len(skills), 4))))
    return FitRubric(skills_match=pct, seniority_match=100, location_match=100, domain_match=pct,
                     fit_score=pct, reasons=[f"matched skills: {', '.join(hit) or 'none'}"])


@dataclass
class GraphDeps:
    dispatch: DispatchDeps
    settings: Settings = field(default_factory=get_settings)
    score_fn: ScoreFn = heuristic_score
    tailor_fn: TailorFn | None = None

    @property
    def profile(self) -> MasterProfile:
        return self.dispatch.profile

    @property
    def sessionmaker(self) -> async_sessionmaker[AsyncSession]:
        return self.dispatch.sessionmaker


async def _set_status(deps: GraphDeps, job_id: str, status: str) -> None:
    async with deps.sessionmaker() as s, s.begin():
        job = await s.get(Job, uuid.UUID(job_id))
        if job is not None:
            job.status = status


def build_apply_graph(deps: GraphDeps, checkpointer: Any | None = None):
    async def load(job_id: str) -> Job:
        async with deps.sessionmaker() as s:
            job = await s.get(Job, uuid.UUID(job_id))
        assert job is not None, f"job {job_id} not found"
        return job

    async def hard_filter(state: GraphState) -> GraphState:
        job = await load(state["job_id"])
        nj = NormalizedJob(company_norm=job.company_norm, title_norm=job.title_norm, location=job.location,
                           work_mode=job.work_mode or "unknown", jd_text=job.jd_text)
        r = prefilter_job(nj, deps.profile.constraints)
        if not r.passed:
            return {"reason": f"hard_filter:{r.reason}", "outcome": "filtered"}
        async with deps.sessionmaker() as s:
            if await in_cooldown(s, job.company_norm, job.title_norm, exclude_job_id=job.id):
                return {"reason": "hard_filter:cooldown_90d", "outcome": "filtered"}
        return {"outcome": "passed"}

    async def score_job(state: GraphState) -> GraphState:
        job = await load(state["job_id"])
        rubric = await deps.score_fn(job, deps.profile)
        out: GraphState = {"fit_score": rubric.fit_score, "rubric": rubric.model_dump()}
        async with deps.sessionmaker() as s, s.begin():
            j = await s.get(Job, job.id)
            j.fit_score, j.rubric_json = rubric.fit_score, rubric.model_dump()
        if rubric.fit_score < deps.settings.FIT_THRESHOLD:
            out.update(reason=f"score_below_{deps.settings.FIT_THRESHOLD}", outcome="low_score")
        return out

    async def tailor_docs(state: GraphState) -> GraphState:
        job = await load(state["job_id"])
        if deps.tailor_fn:
            resume, note = await deps.tailor_fn(job, deps.profile)
        else:
            resume, note = deps.settings.DEFAULT_RESUME_PATH, None
        await _set_status(deps, state["job_id"], "pending_approval")
        return {"resume_path": resume, "cover_note": note}

    async def hitl_approval(state: GraphState) -> GraphState:
        job = await load(state["job_id"])
        # Everything above interrupt() re-runs on resume, so it must stay side-effect free.
        decision = interrupt({
            "job_id": state["job_id"], "company": job.company_norm, "role": job.title_norm,
            "score": state.get("fit_score"), "missing_skills": state.get("rubric", {}).get("red_flags", []),
            "resume_path": state.get("resume_path"), "cover_note": state.get("cover_note"),
            "apply_type": job.apply_type})
        if decision.get("action") == "approve":
            return {"approved": True, "cover_note": decision.get("cover_note") or state.get("cover_note")}
        return {"approved": False, "reason": "skipped_by_user", "outcome": "skipped"}

    async def dispatch_ready(state: GraphState) -> GraphState:
        out = await dispatch_ready_node(dict(state), deps.dispatch)
        res = out["dispatch"]
        st = res["status"]
        await _set_status(deps, state["job_id"], "new" if st in ("error", "skipped", "cap_reached")
                          else "dry_run" if st.startswith("dry_run") else "needs_human" if st == "needs_human"
                          else "dispatched")
        return {"dispatch": res, "outcome": res["status"]}

    async def archive(state: GraphState) -> GraphState:
        status = "filtered" if state.get("outcome") == "filtered" else "archived"
        await _set_status(deps, state["job_id"], status)
        return {"outcome": state.get("outcome", "archived")}

    g = StateGraph(GraphState)
    for name, fn in [("hard_filter", hard_filter), ("score_job", score_job), ("tailor_docs", tailor_docs),
                     ("hitl_approval", hitl_approval), ("dispatch_ready", dispatch_ready), ("archive", archive)]:
        g.add_node(name, fn)
    g.add_edge(START, "hard_filter")
    g.add_conditional_edges("hard_filter", lambda s: "archive" if s["outcome"] == "filtered" else "score_job",
                            ["archive", "score_job"])
    g.add_conditional_edges("score_job", lambda s: "archive" if s.get("outcome") == "low_score" else "tailor_docs",
                            ["archive", "tailor_docs"])
    g.add_edge("tailor_docs", "hitl_approval")
    g.add_conditional_edges("hitl_approval", lambda s: "dispatch_ready" if s.get("approved") else "archive",
                            ["dispatch_ready", "archive"])
    g.add_edge("dispatch_ready", END)
    g.add_edge("archive", END)
    return g.compile(checkpointer=checkpointer)


def pg_uri(settings: Settings | None = None) -> str:
    return (settings or get_settings()).DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://")


@asynccontextmanager
async def open_checkpointer(settings: Settings | None = None):
    async with AsyncPostgresSaver.from_conn_string(pg_uri(settings)) as cp:
        await cp.setup()
        yield cp


def thread_config(job_id: str | uuid.UUID) -> dict[str, Any]:
    return {"configurable": {"thread_id": f"apply-{job_id}"}}


def pending_interrupt(result: dict[str, Any]) -> dict[str, Any] | None:
    ints = result.get("__interrupt__")
    return ints[0].value if ints else None


async def start_thread(graph, job_id: str | uuid.UUID, *, dry_run: bool = True, ats: str | None = None) -> dict[str, Any]:
    return await graph.ainvoke({"job_id": str(job_id), "dry_run": dry_run, "ats": ats}, thread_config(job_id))


async def resume_thread(graph, job_id: str | uuid.UUID, decision: dict[str, Any]) -> dict[str, Any]:
    return await graph.ainvoke(Command(resume=decision), thread_config(job_id))
