"""Verified Q&A memory: only user-approved answers are stored; lookup by pgvector cosine similarity."""
from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from job_agent.db.models import QAMemory

QA_THRESHOLD = 0.88
Embedder = Callable[[str], Awaitable[list[float]]]


@dataclass
class QAHit:
    id: uuid.UUID
    question_text: str
    answer: str
    similarity: float


async def lookup_answer(session: AsyncSession, question: str, embed: Embedder,
                        threshold: float = QA_THRESHOLD) -> QAHit | None:
    """Best stored answer whose question similarity is >= threshold, else None."""
    vec = await embed(question)
    dist = QAMemory.question_embedding.cosine_distance(vec)
    stmt = (select(QAMemory, dist.label("dist")).where(QAMemory.question_embedding.is_not(None))
            .order_by(dist).limit(1))
    row = (await session.execute(stmt)).first()
    if row is None:
        return None
    sim = 1.0 - float(row.dist)
    if sim < threshold:
        return None
    m = row.QAMemory
    return QAHit(m.id, m.question_text, m.verified_answer, sim)


async def store_answer(session: AsyncSession, question: str, answer: str, embed: Embedder) -> uuid.UUID:
    """Persist a USER-APPROVED answer (never call this with unreviewed LLM output)."""
    m = QAMemory(question_text=question, question_embedding=await embed(question), verified_answer=answer)
    session.add(m)
    await session.flush()
    return m.id
