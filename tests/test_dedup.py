import uuid
from datetime import datetime, timedelta, timezone

from job_agent.db.dedup import (check_duplicate, compute_content_hash, find_hash_duplicate,
                                find_semantic_duplicate, in_cooldown, insert_raw_opportunity)
from job_agent.db.models import Application, Job


def vec(*head: float) -> list[float]:
    return list(head) + [0.0] * (768 - len(head))


async def make_job(session, company="acme", title="swe", jd="jd text", emb=None) -> Job:
    rid = await insert_raw_opportunity(session, source="t", external_id=str(uuid.uuid4()))
    job = Job(raw_id=rid, company_norm=company, title_norm=title, jd_text=jd,
              content_hash=compute_content_hash(jd), embedding=emb)
    session.add(job)
    await session.commit()
    return job


async def test_raw_insert_idempotent(session):
    first = await insert_raw_opportunity(session, source="gmail", external_id="x1", raw_payload={"a": 1})
    second = await insert_raw_opportunity(session, source="gmail", external_id="x1", raw_payload={"a": 2})
    await session.commit()
    assert first is not None and second is None
    other = await insert_raw_opportunity(session, source="other", external_id="x1")
    assert other is not None


async def test_hash_dedup(session):
    job = await make_job(session, jd="Hello   World")
    assert await find_hash_duplicate(session, compute_content_hash("hello world")) == job.id


async def test_semantic_near_duplicate(session):
    job = await make_job(session, emb=vec(1.0, 0.0))
    hit = await find_semantic_duplicate(session, vec(1.0, 0.05))  # cos ~0.9988
    assert hit is not None and hit[0] == job.id and hit[1] > 0.92
    assert await find_semantic_duplicate(session, vec(0.0, 1.0)) is None  # orthogonal
    assert await find_semantic_duplicate(session, vec(1.0, 0.6)) is None  # cos ~0.857
    assert await check_duplicate(session, company_norm="z", title_norm="z",
                                 content_hash="nope", embedding=vec(1.0, 0.05)) == "semantic"


async def test_cooldown_90_days(session):
    now = datetime.now(timezone.utc)
    old = await make_job(session, company="oldco", title="swe")
    recent = await make_job(session, company="newco", title="swe")
    session.add_all([
        Application(job_id=old.id, status="submitted", submitted_at=now - timedelta(days=91)),
        Application(job_id=recent.id, status="submitted", submitted_at=now - timedelta(days=10)),
    ])
    await session.commit()
    assert await in_cooldown(session, "newco", "swe") is True
    assert await in_cooldown(session, "oldco", "swe") is False
    assert await in_cooldown(session, "other", "swe") is False
    assert await check_duplicate(session, company_norm="newco", title_norm="swe",
                                 content_hash="unique") == "cooldown"
