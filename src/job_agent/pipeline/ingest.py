"""connectors -> raw_opportunities -> prefilter -> Flash extract -> hash/embedding -> dedup -> jobs."""
from __future__ import annotations

import asyncio
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from job_agent.connectors.base import BaseConnector
from job_agent.db.dedup import (check_duplicate, compute_content_hash, insert_raw_opportunity,
                                normalize_name)
from job_agent.db.models import Job, RawOpportunity as RawRow
from job_agent.llm.client import LLM
from job_agent.pipeline.prefilter import prefilter_job, prefilter_text
from job_agent.schemas import Constraints, NormalizedJob, RawOpportunity

log = logging.getLogger(__name__)


@dataclass
class IngestStats:
    fetched: int = 0
    jobs_added: int = 0
    outcomes: Counter = field(default_factory=Counter)

    def __str__(self) -> str:
        return f"fetched={self.fetched} jobs_added={self.jobs_added} outcomes={dict(self.outcomes)}"


@dataclass
class _Prepared:
    raw: RawOpportunity
    outcome: str                      # ok | prefiltered | not_job | skipped_no_llm | error
    job: NormalizedJob | None = None
    embedding: list[float] | None = None
    store_raw: bool = True


def _structured_to_job(p: dict) -> NormalizedJob:
    return NormalizedJob(
        company_norm=p.get("company", ""), title_norm=p.get("title", ""), location=p.get("location"),
        work_mode=p.get("work_mode", "unknown") if p.get("work_mode") in ("remote", "hybrid", "onsite") else "unknown",
        jd_text=p.get("jd_text", ""))


async def _prepare(raw: RawOpportunity, c: Constraints, llm: LLM | None,
                   sem: asyncio.Semaphore) -> _Prepared:
    payload = raw.raw_payload
    try:
        if payload.get("kind") == "structured":
            job = _structured_to_job(payload)
            if not (r := prefilter_job(job, c)).passed:
                return _Prepared(raw, f"prefiltered:{r.reason.split(':')[0]}")
        else:
            text = payload.get("text", "")
            if not (r := prefilter_text(text, c)).passed:
                return _Prepared(raw, f"prefiltered:{r.reason.split(':')[0]}")
            if llm is None:
                return _Prepared(raw, "skipped_no_llm", store_raw=False)
            async with sem:
                job = await llm.extract_job(text)
            if not job.is_job_post:
                return _Prepared(raw, "not_job")
            job.jd_text = job.jd_text or text
            if not (r := prefilter_job(job, c)).passed:
                return _Prepared(raw, f"prefiltered:{r.reason.split(':')[0]}")
        if not job.company_norm or not job.title_norm:
            return _Prepared(raw, "prefiltered:incomplete")
        embedding = None
        if llm is not None:
            async with sem:
                embedding = await llm.embed_text(f"{job.company_norm} {job.title_norm}\n{job.jd_text}")
        return _Prepared(raw, "ok", job, embedding)
    except Exception as e:  # network/LLM failure: do NOT store raw, so it is retried next run
        log.warning("prepare failed for %s/%s: %s", raw.source, raw.external_id, e)
        return _Prepared(raw, "error", store_raw=False)


async def _raw_exists(session: AsyncSession, raw: RawOpportunity) -> bool:
    stmt = select(RawRow.id).where(RawRow.source == raw.source, RawRow.external_id == raw.external_id)
    return (await session.execute(stmt)).first() is not None


async def run_ingest(connectors: list[BaseConnector], since: datetime, constraints: Constraints,
                     sessionmaker: async_sessionmaker[AsyncSession], llm: LLM | None,
                     limit: int | None = None, concurrency: int = 4) -> IngestStats:
    stats = IngestStats()
    sem = asyncio.Semaphore(concurrency)
    for conn in connectors:
        try:
            raws = await conn.fetch(since)
        except Exception as e:
            log.warning("connector %s failed: %s", conn.source_name, e)
            stats.outcomes[f"{conn.source_name}:connector_error"] += 1
            continue
        if limit:
            raws = raws[:limit]
        stats.fetched += len(raws)

        async with sessionmaker() as session:
            fresh = []
            for r in raws:
                if await _raw_exists(session, r):
                    stats.outcomes["already_ingested"] += 1
                else:
                    fresh.append(r)
        prepared = await asyncio.gather(*(_prepare(r, constraints, llm, sem) for r in fresh))

        for p in prepared:  # sequential DB phase keeps dedup race-free
            stats.outcomes[p.outcome] += 1
            if not p.store_raw:
                continue
            async with sessionmaker() as session, session.begin():
                raw_id = await insert_raw_opportunity(
                    session, source=p.raw.source, external_id=p.raw.external_id,
                    raw_payload=p.raw.raw_payload, url=p.raw.url)
                if raw_id is None or p.job is None:
                    continue
                co, ti = normalize_name(p.job.company_norm), normalize_name(p.job.title_norm)
                chash = compute_content_hash(p.job.jd_text)
                if reason := await check_duplicate(session, company_norm=co, title_norm=ti,
                                                   content_hash=chash, embedding=p.embedding):
                    stats.outcomes[f"duplicate:{reason}"] += 1
                    continue
                session.add(Job(
                    raw_id=raw_id, company_norm=co, title_norm=ti, location=p.job.location,
                    work_mode=p.job.work_mode, apply_type=p.job.apply_type, contact_target=p.job.contact_target,
                    jd_text=p.job.jd_text, content_hash=chash, embedding=p.embedding))
                stats.jobs_added += 1
    return stats
