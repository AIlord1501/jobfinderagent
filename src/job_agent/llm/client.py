"""Thin wrapper over the official google-genai SDK. Always uses Pydantic response_schema."""
from __future__ import annotations

import math
from typing import Protocol

from google import genai
from google.genai import types

from job_agent.schemas import NormalizedJob
from job_agent.settings import Settings, get_settings

EMBED_DIM = 768

EXTRACT_SYSTEM = """You extract structured data from a single raw posting (job board post, email alert, \
chat message, or screenshot). Rules:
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
    vec = list(vec)[:EMBED_DIM]
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class GeminiClient:
    def __init__(self, settings: Settings | None = None, client: genai.Client | None = None):
        self.settings = settings or get_settings()
        if client is None:
            if not self.settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not set")
            client = genai.Client(api_key=self.settings.gemini_api_key)
        self._client = client

    async def extract_job(self, raw_text: str, image_bytes: bytes | None = None) -> NormalizedJob:
        parts: list[types.Part | str] = [raw_text[:20000]]
        if image_bytes:
            parts.append(types.Part.from_bytes(data=image_bytes, mime_type="image/png"))
        resp = await self._client.aio.models.generate_content(
            model=self.settings.extract_model,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=EXTRACT_SYSTEM,
                response_mime_type="application/json",
                response_schema=NormalizedJob,
                temperature=0.0,
            ),
        )
        return NormalizedJob.model_validate_json(resp.text)

    async def embed_text(self, text: str) -> list[float]:
        resp = await self._client.aio.models.embed_content(
            model=self.settings.embed_model,
            contents=text[:8000],
            config=types.EmbedContentConfig(output_dimensionality=EMBED_DIM),
        )
        return _normalize_vec(resp.embeddings[0].values)


_default: GeminiClient | None = None


def _get_default() -> GeminiClient:
    global _default
    if _default is None:
        _default = GeminiClient()
    return _default


async def extract_job(raw_text: str, image_bytes: bytes | None = None) -> NormalizedJob:
    return await _get_default().extract_job(raw_text, image_bytes)


async def embed_text(text: str) -> list[float]:
    return await _get_default().embed_text(text)
