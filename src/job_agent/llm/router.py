"""Task-specific LLM entry points (smart / vision models) on top of litellm."""
from __future__ import annotations

import base64
import json

import litellm

from job_agent.config import Settings, get_settings
from job_agent.llm.client import _is_ollama, _kwargs, with_retries
from job_agent.schemas import AnswerResult, MasterProfile, SubmissionCheck

VISION_SYSTEM = """You inspect a screenshot of a job application web page. Respond with JSON only:
- submitted: true ONLY if a success/confirmation message (e.g. 'Thank you for applying') is clearly visible.
- form_filled: true if the form fields appear populated with values.
- errors_visible: true if validation errors, a captcha or a bot-check is visible.
- summary: one short sentence describing what you see."""

ANSWER_SYSTEM = """You answer a job-application question on behalf of a candidate using ONLY the verified \
profile JSON provided. Respond with JSON {"answer": str, "confidence": float 0-1}.
- If the profile does not clearly contain the facts needed, answer "" with confidence <= 0.3.
- NEVER invent employers, dates, metrics, projects, visa/legal status, salary or personal facts.
- confidence >= 0.85 only when the answer is directly supported by the profile."""


async def verify_submission_screenshot(image_bytes: bytes, settings: Settings | None = None) -> SubmissionCheck:
    s = settings or get_settings()
    model = s.LLM_VISION_MODEL
    b64 = base64.b64encode(image_bytes).decode()
    extra = {"num_ctx": s.LLM_NUM_CTX} if _is_ollama(model) else {}

    async def call() -> SubmissionCheck:
        resp = await litellm.acompletion(
            model=model,
            messages=[{"role": "system", "content": VISION_SYSTEM},
                      {"role": "user", "content": [
                          {"type": "text", "text": "Describe this application page state."},
                          {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}],
            response_format=SubmissionCheck, temperature=0.0, **extra, **_kwargs(model, s))
        return SubmissionCheck.model_validate_json(resp.choices[0].message.content)

    return await with_retries(call, s.LLM_MAX_RETRIES)


async def answer_question(question: str, profile: MasterProfile, settings: Settings | None = None) -> AnswerResult:
    """Ask LLM_SMART_MODEL for {answer, confidence}, grounded in the master profile only."""
    s = settings or get_settings()
    model = s.LLM_SMART_MODEL
    extra = {"num_ctx": s.LLM_NUM_CTX} if _is_ollama(model) else {}
    ctx = json.dumps(profile.model_dump(), ensure_ascii=False)

    async def call() -> AnswerResult:
        resp = await litellm.acompletion(
            model=model,
            messages=[{"role": "system", "content": ANSWER_SYSTEM},
                      {"role": "user", "content": f"PROFILE:\n{ctx}\n\nQUESTION: {question}"}],
            response_format=AnswerResult, temperature=0.0, **extra, **_kwargs(model, s))
        return AnswerResult.model_validate_json(resp.choices[0].message.content)

    return await with_retries(call, s.LLM_MAX_RETRIES)
