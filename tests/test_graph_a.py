from sqlalchemy import func, select, text
from test_apply import (FIX, PROFILE, FakeGmail, _job, make_filler, resume_pdf, seed_auth_answer, sm,  # noqa: F401
                        settings)

from job_agent.db.models import Application, Job
from job_agent.executor.dispatch import DispatchDeps
from job_agent.graphs.apply_graph import (GraphDeps, build_apply_graph, open_checkpointer, pending_interrupt,
                                          resume_thread, start_thread, thread_config)
from job_agent.schemas import AnswerResult

GOOD_JD = "Build backend services in python with fastapi and postgresql."


async def answer(q):
    return AnswerResult(answer="ok", confidence=0.95)


def make_deps(tmp_path, sm, gmail, resume="resume.pdf") -> GraphDeps:
    st = settings(tmp_path, DEFAULT_RESUME_PATH=resume)
    return GraphDeps(DispatchDeps(PROFILE, sm, make_filler(tmp_path, sm, answer), gmail), st)


async def new_job(session, **kw) -> Job:
    base = dict(company_norm="acme", title_norm="software engineer", location="Remote", work_mode="remote",
                apply_type="email", contact_target="jobs@acme.example")
    jd = kw.pop("jd_text", GOOD_JD)
    j = await _job(session, **{**base, **kw})
    j.jd_text = jd
    await session.commit()
    return j


async def job_status(sm, jid) -> str:
    async with sm() as s:
        return (await s.get(Job, jid)).status


async def test_interrupt_persists_survives_restart_and_resumes_on_approve(tmp_path, session, sm, resume_pdf):
    job = await new_job(session)
    gmail = FakeGmail()

    # worker #1: run until the HITL interrupt, then "crash" (context + graph discarded)
    async with open_checkpointer() as cp:
        res = await start_thread(build_apply_graph(make_deps(tmp_path, sm, gmail, resume_pdf), cp), job.id, dry_run=False)
    p = pending_interrupt(res)
    assert p and p["company"] == "acme" and p["score"] >= 75 and p["role"] == "software engineer"
    assert gmail.created == []                                   # nothing dispatched before approval
    assert await job_status(sm, job.id) == "pending_approval"

    # the paused state really lives in Postgres
    async with sm() as s:
        n = (await s.execute(text("select count(*) from checkpoints where thread_id = :t"),
                             {"t": thread_config(job.id)["configurable"]["thread_id"]})).scalar_one()
    assert n > 0

    # worker #2: brand-new process objects; resume from Postgres with Approve + edited note
    async with open_checkpointer() as cp:
        graph = build_apply_graph(make_deps(tmp_path, sm, gmail, resume_pdf), cp)
        st = await graph.aget_state(thread_config(job.id))
        assert st.next == ("hitl_approval",)
        res = await resume_thread(graph, job.id, {"action": "approve", "cover_note": "Edited note."})
    assert res["outcome"] == "draft_created" and len(gmail.created) == 1
    assert await job_status(sm, job.id) == "dispatched"
    async with sm() as s:
        app = (await s.execute(select(Application).where(Application.job_id == job.id))).scalar_one()
    assert app.status == "draft_created" and app.cover_note == "Edited note."


async def test_skip_archives_and_never_dispatches(tmp_path, session, sm, resume_pdf):
    job = await new_job(session)
    gmail = FakeGmail()
    async with open_checkpointer() as cp:
        graph = build_apply_graph(make_deps(tmp_path, sm, gmail, resume_pdf), cp)
        assert pending_interrupt(await start_thread(graph, job.id, dry_run=False))
    async with open_checkpointer() as cp:
        graph = build_apply_graph(make_deps(tmp_path, sm, gmail, resume_pdf), cp)
        res = await resume_thread(graph, job.id, {"action": "skip"})
    assert res["outcome"] == "skipped" and gmail.created == []
    assert await job_status(sm, job.id) == "archived"
    async with sm() as s:
        assert (await s.execute(select(func.count()).select_from(Application))).scalar_one() == 0


async def test_low_score_and_hard_filter_archive_without_interrupt(tmp_path, session, sm):
    low = await new_job(session, jd_text="Looking for a pastry chef.")
    senior = await new_job(session, title_norm="senior software engineer", company_norm="initech")
    async with open_checkpointer() as cp:
        graph = build_apply_graph(make_deps(tmp_path, sm, FakeGmail()), cp)
        r1 = await start_thread(graph, low.id)
        r2 = await start_thread(graph, senior.id)
    assert pending_interrupt(r1) is None and r1["reason"].startswith("score_below") and r1["fit_score"] < 75
    assert pending_interrupt(r2) is None and r2["reason"] == "hard_filter:seniority"
    assert await job_status(sm, low.id) == "archived" and await job_status(sm, senior.id) == "filtered"


async def test_ats_executor_wired_into_dispatch_ready_dry_run(tmp_path, session, sm, resume_pdf):
    await seed_auth_answer(sm)
    job = await new_job(session, company_norm="globex", apply_type="web_form",
                        url=(FIX / "greenhouse_form.html").as_uri())
    async with open_checkpointer() as cp:
        graph = build_apply_graph(make_deps(tmp_path, sm, None, resume_pdf), cp)
        assert pending_interrupt(await start_thread(graph, job.id, dry_run=True, ats="greenhouse"))
        res = await resume_thread(graph, job.id, {"action": "approve"})
    assert res["dispatch"]["status"] == "dry_run_filled"
    assert {"first_name", "email"} <= set(res["dispatch"]["fields_filled"])
    async with sm() as s:
        app = (await s.execute(select(Application).where(Application.job_id == job.id))).scalar_one()
    assert app.status == "dry_run" and app.screenshot_path
