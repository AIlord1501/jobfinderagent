from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from datetime import datetime, timedelta, timezone

from job_agent.connectors.registry import ALL_SOURCES, build_connectors, load_sources_config
from job_agent.db.session import make_engine, make_sessionmaker
from job_agent.pipeline.ingest import run_ingest
from job_agent.schemas import MasterProfile
from job_agent.config import get_settings


def _make_llm(s):
    """LLMClient, or None (with a warning) when a local Ollama server is configured but unreachable."""
    from job_agent.llm.client import LLMClient
    models = [s.LLM_FAST_MODEL, s.EMBEDDING_MODEL]
    if any(m.startswith(("ollama/", "ollama_chat/")) for m in models):
        import httpx
        try:
            httpx.get(f"{s.OLLAMA_API_BASE}/api/tags", timeout=3).raise_for_status()
        except httpx.HTTPError:
            print(f"WARNING: Ollama not reachable at {s.OLLAMA_API_BASE} - unstructured sources are "
                  "skipped and structured jobs are stored without embeddings.", file=sys.stderr)
            return None
    return LLMClient(s)


async def _ingest(args: argparse.Namespace) -> int:
    s = get_settings()
    profile = MasterProfile.load(s.PROFILE_PATH)
    if args.mock:
        from job_agent.mock import MockConnector, MockLLM
        connectors, llm = [MockConnector()], MockLLM()
    else:
        names = [x.strip() for x in args.sources.split(",")] if args.sources else None
        connectors = build_connectors(load_sources_config(s.SOURCES_PATH), names)
        llm = _make_llm(s)
    since = datetime.now(timezone.utc) - timedelta(days=args.since_days)
    engine = make_engine(null_pool=True)
    try:
        stats = await run_ingest(connectors, since, profile.constraints, make_sessionmaker(engine),
                                 llm, limit=args.limit)
    finally:
        await engine.dispose()
    print(stats)
    return 0


async def _fill_form(args: argparse.Namespace) -> int:
    from job_agent.db.qa_memory import QA_THRESHOLD  # noqa: F401
    from job_agent.executor.ats_filler import ATSFiller
    from job_agent.llm.client import LLMClient
    from job_agent.llm.router import answer_question, verify_submission_screenshot
    s = get_settings()
    if args.no_jitter:
        s.APPLY_JITTER_MIN = s.APPLY_JITTER_MAX = 0.0
    profile = MasterProfile.load(s.PROFILE_PATH)
    llm = LLMClient(s)
    engine = make_engine(null_pool=True)
    try:
        filler = ATSFiller(profile, make_sessionmaker(engine), llm.embed_text,
                           lambda q: answer_question(q, profile, s),
                           lambda b: verify_submission_screenshot(b, s), settings=s)
        r = await filler.fill(args.url, args.ats, args.resume, args.job_key, dry_run=True)
    finally:
        await engine.dispose()
    print(f"status={r.status} reason={r.reason!r}\nscreenshot={r.screenshot_path}\n"
          f"fields_filled={r.fields_filled} resume_uploaded={r.uploaded_resume}\n"
          f"answers={r.answers}\nvision_check={r.vision_check}")
    return 0 if r.status in ("dry_run_filled", "needs_human") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="job_agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="Fetch, filter, normalize and dedupe opportunities")
    ing.add_argument("--once", action="store_true", help="run a single pass (required for now)")
    ing.add_argument("--sources", help=f"comma list from: {','.join(ALL_SOURCES)} (default: all)")
    ing.add_argument("--mock", action="store_true", help="offline fixtures + fake LLM")
    ing.add_argument("--since-days", type=int, default=30)
    ing.add_argument("--limit", type=int, help="max items per connector")
    ff = sub.add_parser("fill-form", help="Fill an ATS application form (dry-run only from the CLI)")
    ff.add_argument("--url", required=True)
    ff.add_argument("--ats", choices=["greenhouse", "lever", "ashby", "wellfound"])
    ff.add_argument("--resume", required=True, help="path to resume PDF")
    ff.add_argument("--job-key", default="cli-test")
    ff.add_argument("--dry-run", action="store_true", help="required: never clicks final Submit")
    ff.add_argument("--no-jitter", action="store_true", help="skip the 10-20s anti-ban delay (local mocks only)")
    sub.add_parser("auth-gmail", help="one-time Gmail OAuth (run on a machine with a browser)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.cmd == "auth-gmail":
        from job_agent.connectors.gmail_alerts import authorize_interactive
        authorize_interactive()
        return 0
    if args.cmd == "fill-form":
        if not args.dry_run:
            parser.error("live submission only happens via Graph A after Telegram approval; use --dry-run")
        return asyncio.run(_fill_form(args))
    if not args.once:
        parser.error("only --once is supported until the scheduler milestone")
    return asyncio.run(_ingest(args))


if __name__ == "__main__":
    raise SystemExit(main())
