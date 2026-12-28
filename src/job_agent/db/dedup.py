"""Deduplication: idempotent raw ingest, hash dedup, semantic dedup, 90-day cooldown."""
from __future__ import annotations

import hashlib
import re
import uuid
from datetime import timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from job_agent.db.models import Application, Job, RawOpportunity

SIMILARITY_THRESHOLD = 0.92
COOLDOWN_DAYS = 90
# Application statuses that do not count toward the cooldown.
NON_BLOCKING_APP_STATUSES = ("cancelled", "rejected_by_user", "dry_run")


def compute_content_hash(jd_text: str) -> str:
    """SHA-256 of whitespace/case-normalized JD text."""
    normalized = re.sub(r"\s+", " ", jd_text).strip().lower()
    return hashlib.sha256(normalized.encode()).hexdigest()


def normalize_name(value: str) -> str:
    """Normalize company/title for cooldown keys."""
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


async def insert_raw_opportunity(
    session: AsyncSession, *, source: str, external_id: str,
    raw_payload: dict[str, Any] | None = None, url: str | None = None,
) -> uuid.UUID | None:
    """Idempotent insert. Returns new id, or None if (source, external_id) already existed."""
    stmt = (
        insert(RawOpportunity)
        .values(source=source, external_id=external_id, raw_payload=raw_payload or {}, url=url)
        .on_conflict_do_nothing(constraint="uq_raw_source_external")
        .returning(RawOpportunity.id)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def find_hash_duplicate(session: AsyncSession, content_hash: str) -> uuid.UUID | None:
    stmt = select(Job.id).where(Job.content_hash == content_hash).limit(1)
    return (await session.execute(stmt)).scalar_one_or_none()


async def find_semantic_duplicate(
    session: AsyncSession, embedding: list[float], threshold: float = SIMILARITY_THRESHOLD,
) -> tuple[uuid.UUID, float] | None:
    """Nearest job by cosine similarity; returns (job_id, similarity) if > threshold."""
    dist = Job.embedding.cosine_distance(embedding)
    stmt = select(Job.id, dist.label("dist")).where(Job.embedding.is_not(None)).order_by(dist).limit(1)
    row = (await session.execute(stmt)).first()
    if row is None:
        return None
    similarity = 1.0 - float(row.dist)
    return (row.id, similarity) if similarity > threshold else None


async def in_cooldown(
    session: AsyncSession, company_norm: str, title_norm: str, *, days: int = COOLDOWN_DAYS,
    exclude_job_id: uuid.UUID | None = None,
) -> bool:
    """True if an application for (company_norm, title_norm) exists within the last `days`."""
    activity = func.coalesce(Application.submitted_at, Application.updated_at)
    stmt = (
        select(Application.id)
        .join(Job, Job.id == Application.job_id)
        .where(
            Job.company_norm == company_norm,
            Job.title_norm == title_norm,
            Application.status.not_in(NON_BLOCKING_APP_STATUSES),
            activity > func.now() - timedelta(days=days),
        )
        .limit(1)
    )
    if exclude_job_id is not None:
        stmt = stmt.where(Job.id != exclude_job_id)
    return (await session.execute(stmt)).first() is not None


async def check_duplicate(
    session: AsyncSession, *, company_norm: str, title_norm: str, content_hash: str,
    embedding: list[float] | None = None,
) -> str | None:
    """Return a reason string ('hash'|'semantic'|'cooldown') or None if job is new."""
    if await find_hash_duplicate(session, content_hash):
        return "hash"
    if embedding is not None and await find_semantic_duplicate(session, embedding):
        return "semantic"
    if await in_cooldown(session, company_norm, title_norm):
        return "cooldown"
    return None
