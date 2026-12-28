"""Playwright ATS form filler (Greenhouse, Lever, Ashby, Wellfound).

Safety: persistent Chromium profile, aiolimiter + 10-20s jitter, daily cap, never solves CAPTCHAs
(-> NEEDS_HUMAN), and the final Submit is clicked ONLY when dry_run=False AND approved=True
(approval comes from the Graph A interrupt() Telegram gate).
"""
from __future__ import annotations

import asyncio
import logging
import random
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from aiolimiter import AsyncLimiter
from playwright.async_api import Locator, Page, async_playwright
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from job_agent.config import Settings, get_settings
from job_agent.db.models import Application
from job_agent.db.qa_memory import Embedder, lookup_answer
from job_agent.executor.notify import telegram_notify
from job_agent.schemas import AnswerResult, MasterProfile, SubmissionCheck

log = logging.getLogger(__name__)

CAPTCHA_SELECTORS = [
    "iframe[src*='recaptcha']", "iframe[src*='hcaptcha']", "iframe[src*='challenges.cloudflare.com']",
    ".g-recaptcha", ".h-captcha", ".cf-turnstile", "[data-sitekey]",
]


@dataclass(frozen=True)
class ATSSpec:
    name: str
    std: dict[str, list[str]]       # standard field -> candidate selectors (first present wins)
    resume: list[str]
    question_block: str
    label: str
    submit: list[str]


SPECS: dict[str, ATSSpec] = {
    "greenhouse": ATSSpec(
        "greenhouse",
        std={"first_name": ["#first_name", "input[name='job_application[first_name]']"],
             "last_name": ["#last_name", "input[name='job_application[last_name]']"],
             "email": ["#email", "input[name='job_application[email]']"],
             "phone": ["#phone", "input[name='job_application[phone]']"],
             "linkedin": ["input[autocomplete='custom-linkedin']", "input[aria-label*='LinkedIn' i]"],
             "github": ["input[aria-label*='GitHub' i]"]},
        resume=["#resume_fieldset input[type=file]", "input[type=file][name*='resume' i]", "input[type=file]"],
        question_block="#custom_fields .field, .custom-question", label="label",
        submit=["#submit_app", "button[type=submit]", "input[type=submit]"]),
    "lever": ATSSpec(
        "lever",
        std={"full_name": ["input[name='name']"], "email": ["input[name='email']"],
             "phone": ["input[name='phone']"], "location": ["input[name='location']"],
             "linkedin": ["input[name='urls[LinkedIn]']"], "github": ["input[name='urls[GitHub]']"]},
        resume=["input[name='resume']", "input[type=file]"],
        question_block=".application-question.custom-question", label=".application-label",
        submit=["#btn-submit", "button[type=submit]"]),
    "ashby": ATSSpec(
        "ashby",
        std={"full_name": ["input[id='_systemfield_name']"], "email": ["input[id='_systemfield_email']"],
             "phone": ["input[type=tel]"]},
        resume=["input[type=file]"],
        question_block=".ashby-application-form-field-entry", label="label",
        submit=["button[type=submit]"]),
    "wellfound": ATSSpec(
        "wellfound",
        std={"full_name": ["input[name*='name' i]"], "email": ["input[type=email]"],
             "phone": ["input[type=tel]"], "linkedin": ["input[name*='linkedin' i]"]},
        resume=["input[type=file]"],
        question_block="form .field, form [data-test='question']", label="label",
        submit=["button[type=submit]"]),
}
_STD_LABEL_RE = re.compile(r"^\s*(first name|last name|full name|name|email|phone|resume|cv|linkedin|github)\b", re.I)


def detect_ats(url: str) -> str | None:
    for key, needle in (("greenhouse", "greenhouse.io"), ("lever", "lever.co"),
                        ("ashby", "ashbyhq.com"), ("wellfound", "wellfound.com")):
        if needle in url:
            return key
    return None


def standard_values(profile: MasterProfile) -> dict[str, str]:
    ident = profile.identity
    first, _, last = ident.full_name.partition(" ")
    links = {k.lower(): v for k, v in ident.links.items()}
    return {"first_name": first, "last_name": last or first, "full_name": ident.full_name,
            "email": ident.email, "phone": ident.phone or "", "location": ident.location or "",
            "linkedin": links.get("linkedin", ""), "github": links.get("github", "")}


@dataclass
class FillResult:
    status: str                       # dry_run_filled | submitted | needs_human | cap_reached
    reason: str = ""
    screenshot_path: str | None = None
    fields_filled: list[str] = field(default_factory=list)
    answers: dict[str, dict] = field(default_factory=dict)   # question -> {answer, confidence, source}
    uploaded_resume: bool = False
    vision_check: SubmissionCheck | None = None


AnswerFn = Callable[[str], Awaitable[AnswerResult]]
VerifyFn = Callable[[bytes], Awaitable[SubmissionCheck]]
Notifier = Callable[[str, str | None], Awaitable[object]]


async def submissions_today(session: AsyncSession) -> int:
    stmt = select(func.count()).select_from(Application).where(
        Application.status == "submitted",
        Application.submitted_at >= func.date_trunc("day", func.now()))
    return (await session.execute(stmt)).scalar_one()


class ATSFiller:
    def __init__(self, profile: MasterProfile, sessionmaker: async_sessionmaker[AsyncSession],
                 embed: Embedder, answer_fn: AnswerFn, verify_fn: VerifyFn | None = None,
                 notifier: Notifier | None = None, settings: Settings | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep):
        self.s = settings or get_settings()
        self.profile, self.sm, self.embed = profile, sessionmaker, embed
        self.answer_fn, self.verify_fn, self.sleep = answer_fn, verify_fn, sleep
        self.notifier = notifier or (lambda text, photo: telegram_notify(text, photo, self.s))
        self.limiter = AsyncLimiter(1, 10)   # at most one application page per 10s, plus jitter below

    # ---- helpers -------------------------------------------------------------------------
    async def _shot(self, page: Page, name: str) -> str:
        d = Path(self.s.OUTPUT_DIR) / "screenshots"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{name}.png"
        await page.screenshot(path=str(path), full_page=True)
        return str(path)

    async def _needs_human(self, page: Page, job_key: str, reason: str, res: FillResult) -> FillResult:
        res.status, res.reason = "needs_human", reason
        res.screenshot_path = await self._shot(page, f"{job_key}-needs-human")
        await self.notifier(f"NEEDS_HUMAN [{job_key}]: {reason}", res.screenshot_path)
        return res

    async def _captcha(self, page: Page) -> bool:
        for sel in CAPTCHA_SELECTORS:
            if await page.locator(sel).count() > 0:
                return True
        return False

    @staticmethod
    async def _first_present(page: Page, selectors: list[str]) -> Locator | None:
        for sel in selectors:
            loc = page.locator(sel)
            if await loc.count() > 0:
                return loc.first
        return None

    async def _answer(self, question: str) -> tuple[AnswerResult, str]:
        async with self.sm() as session:
            hit = await lookup_answer(session, question, self.embed, self.s.QA_SIMILARITY_MIN)
        if hit:
            return AnswerResult(answer=hit.answer, confidence=1.0), "qa_memory"
        return await self.answer_fn(question), "llm"

    # ---- main ----------------------------------------------------------------------------
    async def fill(self, url: str, ats: str | None, resume_path: str, job_key: str,
                   dry_run: bool = True, approved: bool = False) -> FillResult:
        ats = ats or detect_ats(url)
        if ats not in SPECS:
            return FillResult("needs_human", f"unsupported ATS for {url}")
        spec = SPECS[ats]
        res = FillResult("dry_run_filled")

        if not dry_run:
            async with self.sm() as session:
                if await submissions_today(session) >= self.s.APPLY_DAILY_CAP:
                    return FillResult("cap_reached", f"daily cap {self.s.APPLY_DAILY_CAP} reached")

        async with self.limiter:
            await self.sleep(random.uniform(self.s.APPLY_JITTER_MIN, self.s.APPLY_JITTER_MAX))
        async with async_playwright() as pw:
            Path(self.s.BROWSER_PROFILE_DIR).mkdir(parents=True, exist_ok=True)
            ctx = await pw.chromium.launch_persistent_context(
                self.s.BROWSER_PROFILE_DIR, headless=self.s.BROWSER_HEADLESS, viewport={"width": 1280, "height": 1600})
            try:
                page = ctx.pages[0] if ctx.pages else await ctx.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=60000)
                if await self._captcha(page):
                    return await self._needs_human(page, job_key, "CAPTCHA/Turnstile detected", res)

                values = standard_values(self.profile)
                for key, selectors in spec.std.items():
                    loc = await self._first_present(page, selectors)
                    if loc is not None and values.get(key):
                        await loc.fill(values[key])
                        res.fields_filled.append(key)

                resume = await self._first_present(page, spec.resume)
                if resume is not None and resume_path and Path(resume_path).exists():
                    await resume.set_input_files(resume_path)
                    res.uploaded_resume = True

                for block in await page.locator(spec.question_block).all():
                    label = (await block.locator(spec.label).first.inner_text()).strip()
                    ctl = block.locator("textarea, select, input:not([type=hidden]):not([type=file])").first
                    if await ctl.count() == 0 or _STD_LABEL_RE.match(label):
                        continue
                    required = (await ctl.get_attribute("required") is not None
                                or await ctl.get_attribute("aria-required") == "true"
                                or "*" in label or "(required)" in label.lower())
                    if not required:
                        continue
                    if await ctl.input_value():      # already populated (e.g. standard field)
                        continue
                    question = label.replace("*", "").strip()
                    tag = await ctl.evaluate("e => e.tagName.toLowerCase()")
                    itype = (await ctl.get_attribute("type") or "text").lower()
                    if itype in ("radio", "checkbox"):
                        return await self._needs_human(page, job_key, f"unsupported field type '{itype}': {question}", res)
                    ans, source = await self._answer(question)
                    res.answers[question] = {"answer": ans.answer, "confidence": ans.confidence, "source": source}
                    if ans.confidence < self.s.ANSWER_CONFIDENCE_MIN or not ans.answer.strip():
                        return await self._needs_human(
                            page, job_key, f"low-confidence answer ({ans.confidence:.2f}) for: {question}", res)
                    if tag == "select":
                        try:
                            await ctl.select_option(label=ans.answer)
                        except Exception:
                            return await self._needs_human(page, job_key, f"cannot map select option for: {question}", res)
                    else:
                        await ctl.fill(ans.answer)
                    res.fields_filled.append(question)

                if await self._captcha(page):
                    return await self._needs_human(page, job_key, "CAPTCHA/Turnstile detected", res)

                res.screenshot_path = await self._shot(page, f"{job_key}-filled")
                if dry_run or not approved:
                    res.reason = "dry-run: final Submit NOT clicked" if dry_run else "awaiting HITL approval"
                    if self.verify_fn:
                        res.vision_check = await self.verify_fn(Path(res.screenshot_path).read_bytes())
                    return res

                submit = await self._first_present(page, spec.submit)
                if submit is None:
                    return await self._needs_human(page, job_key, "submit button not found", res)
                await submit.click()
                await page.wait_for_load_state("networkidle", timeout=30000)
                res.screenshot_path = await self._shot(page, f"{job_key}-submitted")
                if self.verify_fn:
                    res.vision_check = await self.verify_fn(Path(res.screenshot_path).read_bytes())
                if res.vision_check is not None and not res.vision_check.submitted:
                    return await self._needs_human(page, job_key, f"submission not confirmed: {res.vision_check.summary}", res)
                res.status = "submitted"
                return res
            finally:
                await ctx.close()
