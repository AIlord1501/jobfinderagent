from __future__ import annotations

from datetime import datetime

import httpx

from job_agent.connectors.base import get_json, parse_dt, structured_payload
from job_agent.schemas import RawOpportunity

LEVER_API = "https://api.lever.co/v0/postings/{token}"
ASHBY_API = "https://api.ashbyhq.com/posting-api/job-board/{token}"


def _norm(items: list[dict | str]) -> list[dict]:
    return [b if isinstance(b, dict) else {"token": b, "name": b} for b in items]


class LeverConnector:
    source_name = "lever"
    schedule_cron = "0 */6 * * *"

    def __init__(self, companies: list[dict | str], client: httpx.AsyncClient | None = None):
        self.companies, self._client = _norm(companies), client

    async def fetch(self, since: datetime) -> list[RawOpportunity]:
        out: list[RawOpportunity] = []
        client = self._client or httpx.AsyncClient()
        try:
            for c in self.companies:
                try:
                    data = await get_json(client, LEVER_API.format(token=c["token"]), {"mode": "json"})
                except httpx.HTTPError:
                    continue
                for j in data:
                    created = parse_dt(j.get("createdAt"))
                    if created and created < since:
                        continue
                    cats = j.get("categories") or {}
                    out.append(RawOpportunity(
                        source=self.source_name, external_id=f"{c['token']}:{j['id']}", url=j.get("hostedUrl"),
                        raw_payload=structured_payload(
                            company=c.get("name", c["token"]), title=j.get("text", ""),
                            location=cats.get("location"), jd_text=j.get("descriptionPlain", ""),
                            work_mode=(j.get("workplaceType") or "unknown")),
                    ))
        finally:
            if self._client is None:
                await client.aclose()
        return out


class AshbyConnector:
    source_name = "ashby"
    schedule_cron = "0 */6 * * *"

    def __init__(self, boards: list[dict | str], client: httpx.AsyncClient | None = None):
        self.boards, self._client = _norm(boards), client

    async def fetch(self, since: datetime) -> list[RawOpportunity]:
        out: list[RawOpportunity] = []
        client = self._client or httpx.AsyncClient()
        try:
            for b in self.boards:
                try:
                    data = await get_json(client, ASHBY_API.format(token=b["token"]))
                except httpx.HTTPError:
                    continue
                for j in data.get("jobs", []):
                    published = parse_dt(j.get("publishedAt"))
                    if published and published < since:
                        continue
                    out.append(RawOpportunity(
                        source=self.source_name, external_id=f"{b['token']}:{j['id']}", url=j.get("jobUrl"),
                        raw_payload=structured_payload(
                            company=b.get("name", b["token"]), title=j.get("title", ""),
                            location=j.get("location"), jd_text=j.get("descriptionPlain", ""),
                            work_mode="remote" if j.get("isRemote") else "unknown"),
                    ))
        finally:
            if self._client is None:
                await client.aclose()
        return out
