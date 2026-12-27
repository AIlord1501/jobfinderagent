"""Offline fixtures for `cli ingest --mock` and tests: no network, no Gemini."""
from __future__ import annotations

import hashlib
import re
from datetime import datetime

from job_agent.connectors.base import structured_payload, unstructured_payload
from job_agent.schemas import NormalizedJob, RawOpportunity

SPAM = "Great opportunity!!! Earn $5000/week remote, DM me on WhatsApp. Software engineer not required."
HN_POST = ("Acme Robotics | Software Engineer | Remote (US) | Full-time\n"
           "Build backend services in Python and PostgreSQL. 1+ years experience. Apply: jobs@acme.example")


class MockConnector:
    source_name = "mock"
    schedule_cron = "* * * * *"

    async def fetch(self, since: datetime) -> list[RawOpportunity]:
        return [
            RawOpportunity(source="mock", external_id="s1", url="https://example.com/1",
                           raw_payload=structured_payload(company="Globex", title="Backend Engineer",
                                                          location="Remote - US", jd_text="Python, FastAPI, Postgres.")),
            RawOpportunity(source="mock", external_id="u1", raw_payload=unstructured_payload(HN_POST)),
            RawOpportunity(source="mock", external_id="u2", raw_payload=unstructured_payload(SPAM)),
        ]


class MockLLM:
    """Deterministic stand-in for Gemini."""

    async def extract_job(self, raw_text: str, image_bytes: bytes | None = None) -> NormalizedJob:
        if "Acme Robotics" in raw_text:
            return NormalizedJob(company_norm="Acme Robotics", title_norm="Software Engineer",
                                 location="Remote (US)", work_mode="remote", jd_text=raw_text, min_yoe=1)
        return NormalizedJob(is_job_post=False)

    async def embed_text(self, text: str) -> list[float]:
        # hash-seeded sparse vector; identical text -> identical vector
        h = hashlib.sha256(text.encode()).digest()
        v = [0.0] * 768
        for i, b in enumerate(h):
            v[(i * 24 + b) % 768] = 1.0 + b / 255
        n = sum(x * x for x in v) ** 0.5
        return [x / n for x in v]


def strip(s: str) -> str:
    return re.sub(r"\s+", " ", s)
