import base64
import email
import hashlib
import json
import pathlib
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from playwright.async_api import Locator, async_playwright

from job_agent.config import Settings
from job_agent.db.dedup import compute_content_hash, insert_raw_opportunity
from job_agent.db.models import Application, Job
from job_agent.db.qa_memory import lookup_answer, store_answer
from job_agent.db.session import make_engine, make_sessionmaker
from job_agent.executor.ats_filler import ATSFiller, detect_ats
from job_agent.executor.dispatch import DispatchDeps, dispatch_application, dispatch_ready_node
from job_agent.executor.email_outreach import create_gmail_draft
from job_agent.llm.router import verify_submission_screenshot
from job_agent.schemas import AnswerResult, MasterProfile, SubmissionCheck

ROOT = pathlib.Path(__file__).parent.parent
FIX = ROOT / "tests" / "fixtures" / "mock_ats"
PROFILE = MasterProfile.load(str(ROOT / "config" / "master_profile.yaml"))
AUTH_Q = "Are you authorized to work in the country?"


async def fake_embed(text: str) -> list[float]:
    """Keyword-axis embedding: paraphrases share an axis; small hash noise keeps them <1.0 similar."""
    low = text.lower()
    axis = 0 if "authorized" in low else 1 if "sponsor" in low else 2
    v = [0.0] * 768
    v[axis] = 1.0
    v[10] = (int(hashlib.md5(text.encode()).hexdigest()[:4], 16) % 100) / 1000  # < 0.1
    return v


def settings(tmp_path, **kw) -> Settings:
    return Settings(OUTPUT_DIR=str(tmp_path / "out"), BROWSER_PROFILE_DIR=str(tmp_path / "profile"),
                    APPLY_JITTER_MIN=0, APPLY_JITTER_MAX=0, **kw)


@pytest.fixture
async def resume_pdf(tmp_path):
    path = tmp_path / "resume.pdf"
    async with async_playwright() as p:
        b = await p.chromium.launch()
        page = await b.new_page()
        await page.set_content("<h1>Your Name</h1><p>Resume</p>")
        await page.pdf(path=str(path))
        await b.close()
    return str(path)


@pytest.fixture
async def sm(session):
    engine = make_engine(null_pool=True)
    yield make_sessionmaker(engine)
    await engine.dispose()


def make_filler(tmp_path, sm, answer, verify=None, notes=None, **kw) -> ATSFiller:
    async def notifier(text, photo):
        if notes is not None:
            notes.append((text, photo))
    return ATSFiller(PROFILE, sm, fake_embed, answer, verify, notifier, settings(tmp_path, **kw))


async def seed_auth_answer(sm):
    async with sm() as s, s.begin():
        await store_answer(s, AUTH_Q, "Yes", fake_embed)


# ---- (a) qa_memory ---------------------------------------------------------------------------
async def test_qa_memory_lookup_threshold(session):
    await store_answer(session, AUTH_Q, "Yes", fake_embed)
    await store_answer(session, "Will you require visa sponsorship?", "No", fake_embed)
    await session.commit()
    hit = await lookup_answer(session, "Are you legally authorized to work here?", fake_embed)
    assert hit and hit.answer == "Yes" and hit.similarity >= 0.88
    assert await lookup_answer(session, "What is your favourite color?", fake_embed) is None
    # exact cosine boundary: 0.85 < 0.88 -> miss ; 0.90 -> hit
    async def vec(sim):
        v = [0.0] * 768
        v[0], v[5] = sim, (1 - sim * sim) ** 0.5
        return v
    assert await lookup_answer(session, "x", lambda _: vec(0.85)) is None
    assert (await lookup_answer(session, "x", lambda _: vec(0.90))) is not None


# ---- (b) daily cap ---------------------------------------------------------------------------
async def test_daily_cap_blocks_live_submission(tmp_path, session, sm, resume_pdf):
    rid = await insert_raw_opportunity(session, source="t", external_id="1")
    job = Job(raw_id=rid, company_norm="c", title_norm="t", jd_text="x", content_hash="h")
    session.add(job)
    await session.flush()
    session.add_all([Application(job_id=job.id, status="submitted", submitted_at=datetime.now(timezone.utc))
                     for _ in range(3)])
    await session.commit()

    async def boom(q):
        raise AssertionError("browser/LLM must not run when capped")
    f = make_filler(tmp_path, sm, boom, APPLY_DAILY_CAP=3)
    r = await f.fill((FIX / "greenhouse_form.html").as_uri(), "greenhouse", resume_pdf, "k", dry_run=False, approved=True)
    assert r.status == "cap_reached"


# ---- dry-run fill on the mock ATS ----------------------------------------------------------------
@pytest.fixture
def click_counter(monkeypatch):
    calls = []
    orig = Locator.click

    async def counting(self, *a, **kw):
        calls.append(1)
        return await orig(self, *a, **kw)
    monkeypatch.setattr(Locator, "click", counting)
    return calls


async def test_dry_run_fills_uploads_screenshots_never_submits(tmp_path, sm, resume_pdf, click_counter):
    await seed_auth_answer(sm)
    asked, seen = [], []

    async def answer(q):
        asked.append(q)
        return AnswerResult(answer="Because the mission fits my verified experience.", confidence=0.95)

    async def verify(b):
        seen.append(b)
        return SubmissionCheck(submitted=False, form_filled=True, summary="filled form")

    f = make_filler(tmp_path, sm, answer, verify)
    r = await f.fill((FIX / "greenhouse_form.html").as_uri(), "greenhouse", resume_pdf, "job1", dry_run=True)
    assert r.status == "dry_run_filled", r
    assert {"first_name", "last_name", "email", "phone"} <= set(r.fields_filled)
    assert r.uploaded_resume
    assert r.answers[AUTH_Q]["source"] == "qa_memory" and r.answers[AUTH_Q]["answer"] == "Yes"
    assert asked == ["Why do you want to work here?"]          # only the unanswered, REQUIRED question hits the LLM
    assert pathlib.Path(r.screenshot_path).stat().st_size > 1000
    assert seen and seen[0][:4] == b"\x89PNG" and r.vision_check.form_filled
    assert click_counter == []                                   # final Submit never clicked


async def test_low_confidence_sets_needs_human_and_pings_telegram(tmp_path, sm, resume_pdf):
    notes = []

    async def answer(q):
        return AnswerResult(answer="maybe", confidence=0.84)    # < 0.85
    f = make_filler(tmp_path, sm, answer, notes=notes)
    r = await f.fill((FIX / "greenhouse_form.html").as_uri(), "greenhouse", resume_pdf, "job2", dry_run=True)
    assert r.status == "needs_human" and "low-confidence" in r.reason
    assert len(notes) == 1 and "NEEDS_HUMAN" in notes[0][0] and pathlib.Path(notes[0][1]).exists()


async def test_captcha_needs_human_without_answering(tmp_path, sm, resume_pdf):
    notes = []

    async def answer(q):
        raise AssertionError("must not answer on a captcha page")
    f = make_filler(tmp_path, sm, answer, notes=notes)
    r = await f.fill((FIX / "greenhouse_captcha.html").as_uri(), "greenhouse", resume_pdf, "job3", dry_run=False, approved=True)
    assert r.status == "needs_human" and "CAPTCHA" in r.reason and notes


async def test_approved_live_submit_clicks_once_and_requires_vision_confirmation(tmp_path, sm, resume_pdf, click_counter):
    await seed_auth_answer(sm)

    async def answer(q):
        return AnswerResult(answer="ok", confidence=0.9)

    async def confirmed(b):
        return SubmissionCheck(submitted=True)

    async def not_confirmed(b):
        return SubmissionCheck(submitted=False, summary="no confirmation")
    url = (FIX / "greenhouse_form.html").as_uri()
    r = await make_filler(tmp_path, sm, answer, confirmed).fill(url, "greenhouse", resume_pdf, "j4", dry_run=False, approved=True)
    assert r.status == "submitted" and len(click_counter) == 1
    r = await make_filler(tmp_path, sm, answer, not_confirmed).fill(url, "greenhouse", resume_pdf, "j5", dry_run=False, approved=True)
    assert r.status == "needs_human"
    # not approved -> never clicks even with dry_run=False
    before = len(click_counter)
    r = await make_filler(tmp_path, sm, answer).fill(url, "greenhouse", resume_pdf, "j6", dry_run=False, approved=False)
    assert r.status == "dry_run_filled" and len(click_counter) == before


def test_detect_ats():
    assert detect_ats("https://boards.greenhouse.io/x/jobs/1") == "greenhouse"
    assert detect_ats("https://jobs.lever.co/x/1") == "lever"
    assert detect_ats("https://jobs.ashbyhq.com/x/1") == "ashby"
    assert detect_ats("https://wellfound.com/jobs/1") == "wellfound"
    assert detect_ats("file:///tmp/x.html") is None


# ---- vision ---------------------------------------------------------------------------------
async def test_verify_submission_screenshot_uses_vision_model(monkeypatch):
    import litellm
    calls = []

    async def fake(**kw):
        calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"submitted": True, "form_filled": True, "errors_visible": False, "summary": "Thanks"})))])
    monkeypatch.setattr(litellm, "acompletion", fake)
    chk = await verify_submission_screenshot(b"\x89PNGdata", Settings())
    assert chk.submitted and calls[0]["model"] == "ollama_chat/qwen2.5vl:7b"
    url = calls[0]["messages"][1]["content"][1]["image_url"]["url"]
    assert base64.b64decode(url.split(",", 1)[1]) == b"\x89PNGdata"
    assert calls[0]["response_format"] is SubmissionCheck


# ---- email outreach + dispatch ------------------------------------------------------------------
class FakeGmail:
    def __init__(self):
        self.created = []

    def users(self): return self
    def drafts(self): return self

    def create(self, userId, body):
        self.created.append(body)
        return SimpleNamespace(execute=lambda: {"id": "d1", "message": {"threadId": "t1"}})


async def test_gmail_draft_has_pdf_attachment(resume_pdf):
    svc = FakeGmail()
    out = await create_gmail_draft(svc, to="jobs@acme.example", subject="Hi", body="Body", attachment=resume_pdf)
    assert out == {"draft_id": "d1", "thread_id": "t1"}
    raw = base64.urlsafe_b64decode(svc.created[0]["message"]["raw"])
    msg = email.message_from_bytes(raw)
    assert msg["To"] == "jobs@acme.example"
    parts = list(msg.walk())
    pdf = next(p for p in parts if p.get_content_type() == "application/pdf")
    assert pdf.get_payload(decode=True)[:4] == b"%PDF"


async def _job(session, **kw) -> Job:
    rid = await insert_raw_opportunity(session, source="t", external_id=str(uuid.uuid4()), url=kw.pop("url", None))
    j = Job(raw_id=rid, jd_text="x", content_hash=compute_content_hash(str(uuid.uuid4())), **kw)
    session.add(j)
    await session.commit()
    return j


async def test_dispatch_routes_email_and_ats_and_enforces_cooldown(tmp_path, session, sm, resume_pdf):
    async def answer(q):
        return AnswerResult(answer="ok", confidence=0.95)
    await seed_auth_answer(sm)
    filler = make_filler(tmp_path, sm, answer)
    gmail = FakeGmail()
    deps = DispatchDeps(PROFILE, sm, filler, gmail)

    email_job = await _job(session, company_norm="acme", title_norm="swe", apply_type="email", contact_target="jobs@acme.example")
    out = await dispatch_application(deps, email_job.id, resume_path=resume_pdf, dry_run=False, approved=True)
    assert out["status"] == "draft_created" and len(gmail.created) == 1

    ats_job = await _job(session, company_norm="globex", title_norm="swe", apply_type="web_form",
                         url=(FIX / "greenhouse_form.html").as_uri())
    out = await dispatch_ready_node({"job_id": ats_job.id, "resume_path": resume_pdf, "approved": True, "dry_run": True, "ats": "greenhouse"}, deps)
    assert out["dispatch"]["status"] == "dry_run_filled"
    assert (await dispatch_ready_node({"job_id": ats_job.id, "resume_path": resume_pdf, "approved": False}, deps))["dispatch"]["status"] == "skipped"

    dup = await _job(session, company_norm="acme", title_norm="swe", apply_type="email", contact_target="x@acme.example")
    out = await dispatch_application(deps, dup.id, resume_path=resume_pdf, dry_run=False, approved=True)
    assert out["status"] == "skipped" and "cooldown" in out["reason"]
    assert len(gmail.created) == 1
