"""Gmail DRAFT creation (with PDF attachment) for apply_type == 'email' leads.

Only drafts are created here. Sending an email is a separate, HITL-gated step (never automatic).
"""
from __future__ import annotations

import asyncio
import base64
import mimetypes
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from job_agent.schemas import MasterProfile


def default_cover_note(profile: MasterProfile, company: str, title: str) -> str:
    """Fact-free fallback: uses only identity fields, never invents experience."""
    i = profile.identity
    links = " | ".join(f"{k}: {v}" for k, v in i.links.items())
    return (f"Hello,\n\nI'm writing to apply for the {title} role at {company}. "
            f"My resume is attached.\n\nBest regards,\n{i.full_name}\n{i.email}\n{links}".rstrip())


def build_message(to: str, subject: str, body: str, attachment: str | None, sender: str | None = None) -> EmailMessage:
    msg = EmailMessage()
    msg["To"], msg["Subject"] = to, subject
    if sender:
        msg["From"] = sender
    msg.set_content(body)
    if attachment:
        p = Path(attachment)
        ctype = mimetypes.guess_type(p.name)[0] or "application/pdf"
        main, _, sub = ctype.partition("/")
        msg.add_attachment(p.read_bytes(), maintype=main, subtype=sub, filename=p.name)
    return msg


def _create_draft_sync(service: Any, msg: EmailMessage) -> dict[str, str]:
    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
    draft = service.users().drafts().create(userId="me", body={"message": {"raw": raw}}).execute()
    return {"draft_id": draft["id"], "thread_id": (draft.get("message") or {}).get("threadId", "")}


async def create_gmail_draft(service: Any, *, to: str, subject: str, body: str,
                             attachment: str | None = None) -> dict[str, str]:
    """Create a Gmail draft; returns {'draft_id', 'thread_id'}."""
    msg = build_message(to, subject, body, attachment)
    return await asyncio.to_thread(_create_draft_sync, service, msg)
