"""LLM access via litellm. Defaults to local Ollama; cloud models are swappable through .env."""
from __future__ import annotations

import base64
import json
import logging
import math
from typing import Any, Protocol

import litellm
from pydantic import ValidationError

from job_agent.config import Settings, get_settings
from job_agent.schemas import NormalizedJob

log = logging.getLogger(__name__)
EMBED_DIM = 768

EXTRACT_SYSTEM = """You extract structured data from a single raw posting (job board post, email alert, \
chat message, or screenshot). Respond with JSON only. Rules:
- Set is_job_post=false for spam, recruiter outreach noise, ads, 'seeking work' posts, or general chatter. \
In that case leave other fields empty.
- ONLY copy facts present in the input. Never invent company, title, location, salary or years of experience. \
Use null / "unknown" when absent.
- company_norm and title_norm: concise, original wording (no marketing fluff).
- jd_text: the posting text cleaned of boilerplate, otherwise unchanged.
- min_yoe / max_yoe: only if explicitly stated."""


class LLM(Protocol):
    async def extract_job(self, raw_text: str, image_bytes: bytes | None = None) -> NormalizedJob: ...
    async def embed_text(self, text: str) -> list[float]: ...


def _normalize_vec(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _is_ollama(model: str) -> bool:
    return model.startswith(("ollama/", "ollama_chat/"))


def _kwargs(model: str, s: Settings) -> dict[str, Any]:
    kw: dict[str, Any] = {"timeout": s.LLM_TIMEOUT}
    if _is_ollama(model):
        kw["api_base"] = s.OLLAMA_API_BASE
    elif s.LLM_API_KEY:
        kw["api_key"] = s.LLM_API_KEY
    return kw


async def with_retries(fn, retries: int):
    """Call `fn()` up to 1+retries times when the model emits malformed JSON."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return await fn()
        except (ValidationError, json.JSONDecodeError, ValueError, TypeError) as e:
            last = e
            log.warning("malformed model output (attempt %d/%d): %s", attempt + 1, retries + 1, str(e)[:200])
    raise last  # type: ignore[misc]


class LLMClient:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        if self.s.LLM_FAST_MODEL.startswith("ollama/"):
            raise ValueError("Use the 'ollama_chat/' prefix (not 'ollama/') for chat/structured models")

    async def extract_job(self, raw_text: str, image_bytes: bytes | None = None) -> NormalizedJob:
        s = self.s
        content: Any = raw_text[:20000]
        model = s.LLM_FAST_MODEL
        if image_bytes:
            model = s.LLM_VISION_MODEL
            b64 = base64.b64encode(image_bytes).decode()
            content = [{"type": "text", "text": raw_text[:20000]},
                       {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]
        extra: dict[str, Any] = {"num_ctx": s.LLM_NUM_CTX} if _is_ollama(model) else {}

        async def call() -> NormalizedJob:
            resp = await litellm.acompletion(
                model=model,
                messages=[{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": content}],
                response_format=NormalizedJob, temperature=0.0, **extra, **_kwargs(model, s))
            return NormalizedJob.model_validate_json(resp.choices[0].message.content)

        return await with_retries(call, s.LLM_MAX_RETRIES)

    async def embed_text(self, text: str) -> list[float]:
        s = self.s
        extra = {} if _is_ollama(s.EMBEDDING_MODEL) else {"dimensions": EMBED_DIM}
        resp = await litellm.aembedding(model=s.EMBEDDING_MODEL, input=[text[:8000]],
                                        **extra, **_kwargs(s.EMBEDDING_MODEL, s))
        vec = resp.data[0]["embedding"]
        assert len(vec) == EMBED_DIM, f"expected {EMBED_DIM}-dim embedding, got {len(vec)}"
        return _normalize_vec(vec)


_default: LLMClient | None = None


def _get_default() -> LLMClient:
    global _default
    if _default is None:
        _default = LLMClient()
    return _default


async def extract_job(raw_text: str, image_bytes: bytes | None = None) -> NormalizedJob:
    return await _get_default().extract_job(raw_text, image_bytes)


async def embed_text(text: str) -> list[float]:
    return await _get_default().embed_text(text)
