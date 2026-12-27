import base64
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import litellm
import pytest
from sqlalchemy import func, select

from job_agent.connectors.ats_greenhouse import GreenhouseConnector
from job_agent.connectors.ats_lever_ashby import AshbyConnector, LeverConnector
from job_agent.connectors.gmail_alerts import GmailAlertsConnector
from job_agent.connectors.hn_reddit import HNConnector
from job_agent.connectors.registry import build_connectors
from job_agent.connectors.telegram_channels import TelegramChannelsConnector
from job_agent.db.models import Job, RawOpportunity as RawRow
from job_agent.db.session import make_engine, make_sessionmaker
from job_agent.llm.client import LLMClient
from job_agent.mock import HN_POST, SPAM, MockLLM
from job_agent.pipeline.ingest import run_ingest
from job_agent.pipeline.prefilter import prefilter_job, prefilter_text
from job_agent.schemas import Constraints, NormalizedJob
from job_agent.config import Settings

C = Constraints(target_roles=["Software Engineer"], locations=["Remote", "San Francisco, CA"],
                max_yoe=3, company_blocklist=["BadCorp"])
SINCE = datetime.now(timezone.utc) - timedelta(days=30)
NOW = datetime.now(timezone.utc).isoformat()


def mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def ats_handler(request: httpx.Request) -> httpx.Response:
    u = str(request.url)
    if "greenhouse" in u:
        return httpx.Response(200, json={"jobs": [
            {"id": 1, "title": "Software Engineer", "updated_at": NOW, "absolute_url": "https://gh/1",
             "location": {"name": "Remote - US"}, "content": "&lt;p&gt;Build &lt;b&gt;APIs&lt;/b&gt; in Python&lt;/p&gt;"},
            {"id": 2, "title": "Senior Software Engineer", "updated_at": NOW, "location": {"name": "Remote"}, "content": ""},
            {"id": 3, "title": "Software Engineer", "updated_at": "2020-01-01T00:00:00Z", "location": {"name": "Remote"}, "content": ""},
        ]})
    if "lever" in u:
        return httpx.Response(200, json=[{"id": "l1", "text": "Software Engineer", "createdAt": int(datetime.now().timestamp() * 1000),
                                          "categories": {"location": "Remote"}, "descriptionPlain": "x", "hostedUrl": "https://lever/l1"}])
    if "ashby" in u:
        return httpx.Response(200, json={"jobs": [{"id": "a1", "title": "Software Engineer", "publishedAt": NOW,
                                                   "location": "SF", "isRemote": True, "descriptionPlain": "y", "jobUrl": "u"}]})
    if "hn.algolia" in u:
        q = request.url.params
        if "author_whoishiring" in q["tags"]:
            return httpx.Response(200, json={"hits": [
                {"objectID": "999", "title": "Ask HN: Who wants to be hired?"},
                {"objectID": "100", "title": "Ask HN: Who is hiring? (December 2026)"}]})
        return httpx.Response(200, json={"nbPages": 1, "hits": [
            {"objectID": "5", "parent_id": 100, "comment_text": "Acme Robotics | Software Engineer | Remote<p>Python"},
            {"objectID": "6", "parent_id": 5, "comment_text": "reply, not top-level"}]})
    return httpx.Response(404)


async def test_greenhouse_lever_ashby_hn_connectors():
    c = mock_client(ats_handler)
    gh = await GreenhouseConnector([{"token": "x", "name": "X"}], c).fetch(SINCE)
    assert [r.external_id for r in gh] == ["x:1", "x:2"]  # stale job 3 dropped by `since`
    assert "Build\nAPIs\nin Python" in gh[0].raw_payload["jd_text"].replace(" ", "\n") or "APIs" in gh[0].raw_payload["jd_text"]
    assert len(await LeverConnector(["l"], c).fetch(SINCE)) == 1
    assert (await AshbyConnector(["a"], c).fetch(SINCE))[0].raw_payload["work_mode"] == "remote"
    hn = await HNConnector(client=c).fetch(SINCE)
    assert [r.external_id for r in hn] == ["5"] and "Acme Robotics" in hn[0].raw_payload["text"]


def b64(s: str) -> str:
    return base64.urlsafe_b64encode(s.encode()).decode()


class FakeGmail:
    """Mimics users().messages().list/get().execute()."""
    HTML = ('<html><body><table><tr><td><a href="https://www.linkedin.com/comm/jobs/view/123456/?x=1">Software Engineer</a>'
            '<div>Initech - Remote (United States) - Be part of our platform team building services</div></td></tr></table>'
            '</body></html>')

    def users(self): return self
    def messages(self): return self
    def list(self, **kw): return SimpleNamespace(execute=lambda: {"messages": [{"id": "m1"}]})

    def get(self, **kw):
        msg = {"payload": {"headers": [{"name": "Subject", "value": "New job: Software Engineer"}],
                           "parts": [{"mimeType": "text/html", "body": {"data": b64(self.HTML)}}]}}
        return SimpleNamespace(execute=lambda: msg)


async def test_gmail_alert_parsing_and_telegram_skip():
    raws = await GmailAlertsConnector("q", service=FakeGmail()).fetch(SINCE)
    assert len(raws) == 1 and raws[0].external_id == "m1:123456"
    assert "Initech" in raws[0].raw_payload["text"]
    tg = TelegramChannelsConnector(["chan"], settings=Settings(TELEGRAM_API_ID=0))
    assert await tg.fetch(SINCE) == []  # gracefully skipped
    assert [c.source_name for c in build_connectors({}, ["greenhouse", "hn"])] == ["greenhouse", "hn"]


class FakeLiteLLM:
    """Replaces litellm.acompletion / aembedding."""
    def __init__(self, bad_first: int = 0, emb_dim: int = 768):
        self.calls, self.bad_first, self.emb_dim, self.n = [], bad_first, emb_dim, 0

    async def acompletion(self, **kw):
        self.calls.append(kw)
        self.n += 1
        text = kw["messages"][1]["content"]
        text = text if isinstance(text, str) else text[0]["text"]
        if self.n <= self.bad_first:
            out = "not json {"
        else:
            out = json.dumps({"is_job_post": True, "company_norm": "Acme Robotics", "title_norm": "Software Engineer",
                              "work_mode": "remote", "jd_text": text} if "Acme" in text else {"is_job_post": False})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=out))])

    async def aembedding(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(data=[{"embedding": [3.0, 4.0] + [0.0] * (self.emb_dim - 2)}])


def patch_litellm(monkeypatch, fake: FakeLiteLLM):
    monkeypatch.setattr(litellm, "acompletion", fake.acompletion)
    monkeypatch.setattr(litellm, "aembedding", fake.aembedding)


async def test_llm_extraction_schema_spam_rejection_and_embedding(monkeypatch):
    fake = FakeLiteLLM()
    patch_litellm(monkeypatch, fake)
    g = LLMClient(Settings())
    job, spam = await g.extract_job(HN_POST), await g.extract_job(SPAM)
    assert job.is_job_post and job.company_norm == "Acme Robotics" and job.work_mode == "remote"
    assert spam.is_job_post is False
    kw = fake.calls[0]
    assert kw["model"] == "ollama_chat/qwen2.5:7b" and kw["response_format"] is NormalizedJob
    assert kw["api_base"] == "http://localhost:11434"
    emb = await g.embed_text("hi")
    ekw = fake.calls[-1]
    assert ekw["model"] == "ollama/nomic-embed-text" and ekw["input"] == ["hi"] and ekw["api_base"]
    assert len(emb) == 768 and abs(emb[0] - 0.6) < 1e-9  # L2-normalized


async def test_vision_model_used_for_images(monkeypatch):
    fake = FakeLiteLLM()
    patch_litellm(monkeypatch, fake)
    await LLMClient(Settings()).extract_job("Acme post", image_bytes=b"\x89PNG")
    kw = fake.calls[0]
    assert kw["model"] == "ollama_chat/qwen2.5vl:7b"
    assert kw["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


async def test_malformed_json_retries_then_gives_up(monkeypatch):
    fake = FakeLiteLLM(bad_first=2)  # 2 bad outputs, 3rd good -> within max 2 retries
    patch_litellm(monkeypatch, fake)
    assert (await LLMClient(Settings()).extract_job(HN_POST)).is_job_post
    assert fake.n == 3
    fake = FakeLiteLLM(bad_first=3)
    patch_litellm(monkeypatch, fake)
    with pytest.raises(ValueError):
        await LLMClient(Settings()).extract_job(HN_POST)
    assert fake.n == 3


async def test_embedding_dim_assertion_and_prefix_guard(monkeypatch):
    patch_litellm(monkeypatch, FakeLiteLLM(emb_dim=384))
    with pytest.raises(AssertionError):
        await LLMClient(Settings()).embed_text("x")
    with pytest.raises(ValueError):
        LLMClient(Settings(LLM_FAST_MODEL="ollama/qwen2.5:7b"))


async def test_cloud_override_via_settings(monkeypatch):
    fake = FakeLiteLLM()
    patch_litellm(monkeypatch, fake)
    s = Settings(LLM_FAST_MODEL="gemini/gemini-2.5-flash", LLM_API_KEY="k", EMBEDDING_MODEL="gemini/gemini-embedding-001")
    await LLMClient(s).extract_job(HN_POST)
    await LLMClient(s).embed_text("x")
    assert "api_base" not in fake.calls[0] and fake.calls[0]["api_key"] == "k"
    assert fake.calls[1]["dimensions"] == 768


def test_prefilter():
    assert prefilter_text("BadCorp | Software Engineer | Remote", C).reason.startswith("blocklist")
    assert prefilter_text("Software Engineer, Remote, 5+ years required", C).reason == "yoe:5"
    assert prefilter_text("Software Engineer in Berlin onsite", C).reason == "location"
    assert prefilter_text("Barista wanted Remote", C).reason == "no_role_keyword"
    assert prefilter_text(HN_POST, C).passed
    assert prefilter_job(NormalizedJob(company_norm="A", title_norm="Staff Software Engineer", location="Remote"), C).reason == "seniority"
    assert prefilter_job(NormalizedJob(company_norm="A", title_norm="Software Engineer", location="San Francisco, CA"), C).passed


async def _count(sm, model):
    async with sm() as s:
        return (await s.execute(select(func.count()).select_from(model))).scalar_one()


async def test_unstructured_extraction_spam_and_idempotent_reingest(session):
    engine = make_engine(null_pool=True)
    sm = make_sessionmaker(engine)

    class Unstructured:
        source_name = "hn"
        schedule_cron = "* * * * *"
        async def fetch(self, since):
            from job_agent.connectors.base import unstructured_payload
            from job_agent.schemas import RawOpportunity
            return [RawOpportunity(source="hn", external_id="a", raw_payload=unstructured_payload(HN_POST)),
                    RawOpportunity(source="hn", external_id="b", raw_payload=unstructured_payload(SPAM))]

    gh = GreenhouseConnector([{"token": "x", "name": "X"}], mock_client(ats_handler))
    try:
        s1 = await run_ingest([Unstructured(), gh], SINCE, C, sm, MockLLM())
        assert s1.jobs_added == 2  # Acme (extracted from unstructured) + X Software Engineer
        assert s1.outcomes["not_job"] == 1  # spam rejected by Flash
        assert s1.outcomes["prefiltered:seniority"] == 1
        async with sm() as s:
            jobs = (await s.execute(select(Job))).scalars().all()
            assert {j.company_norm for j in jobs} == {"acme robotics", "x"}
            assert all(j.embedding is not None for j in jobs)
        raw_before = await _count(sm, RawRow)

        s2 = await run_ingest([Unstructured(), gh], SINCE, C, sm, MockLLM())  # re-ingest
        assert s2.jobs_added == 0 and s2.outcomes["already_ingested"] == s2.fetched
        assert await _count(sm, Job) == 2 and await _count(sm, RawRow) == raw_before
    finally:
        await engine.dispose()


async def test_content_duplicate_across_sources_is_dropped(session):
    engine = make_engine(null_pool=True)
    sm = make_sessionmaker(engine)

    class Twice:
        source_name = "t"
        schedule_cron = "* * * * *"
        async def fetch(self, since):
            from job_agent.connectors.base import unstructured_payload
            from job_agent.schemas import RawOpportunity
            return [RawOpportunity(source="t", external_id=str(i), raw_payload=unstructured_payload(HN_POST)) for i in (1, 2)]
    try:
        stats = await run_ingest([Twice()], SINCE, C, sm, MockLLM())
        assert stats.jobs_added == 1 and stats.outcomes["duplicate:hash"] == 1
    finally:
        await engine.dispose()
