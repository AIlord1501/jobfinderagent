from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx
from aiolimiter import AsyncLimiter
from selectolax.lexbor import LexborHTMLParser as HTMLParser

from job_agent.schemas import RawOpportunity

USER_AGENT = "job-agent/0.1 (personal job search; read-only)"


@runtime_checkable
class BaseConnector(Protocol):
    source_name: str
    schedule_cron: str

    async def fetch(self, since: datetime) -> list[RawOpportunity]: ...


_limiters: dict[str, AsyncLimiter] = {}


def limiter_for(domain: str, max_rate: float = 2, time_period: float = 1) -> AsyncLimiter:
    """Shared per-domain rate limiter (default 2 req/s)."""
    import asyncio
    try:  # limiters are bound to an event loop; key by loop to stay safe across runs/tests
        key = f"{id(asyncio.get_running_loop())}:{domain}"
    except RuntimeError:
        key = domain
    if key not in _limiters:
        _limiters[key] = AsyncLimiter(max_rate, time_period)
    return _limiters[key]


async def get_json(client: httpx.AsyncClient, url: str, params: dict[str, Any] | None = None) -> Any:
    async with limiter_for(urlparse(url).netloc):
        resp = await client.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def html_to_text(raw: str) -> str:
    """Convert (possibly entity-escaped) HTML to plain text."""
    if not raw:
        return ""
    unescaped = html.unescape(raw) if "&lt;" in raw else raw
    return HTMLParser(unescaped).text(separator="\n", strip=True)


def parse_dt(value: str | int | float | None) -> datetime | None:
    from datetime import timezone
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1000 if value > 1e11 else value, tz=timezone.utc)
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def structured_payload(*, company: str, title: str, location: str | None, jd_text: str,
                       work_mode: str = "unknown") -> dict[str, Any]:
    return {"kind": "structured", "company": company, "title": title, "location": location,
            "jd_text": jd_text, "work_mode": work_mode}


def unstructured_payload(text: str, **extra: Any) -> dict[str, Any]:
    return {"kind": "unstructured", "text": text, **extra}
