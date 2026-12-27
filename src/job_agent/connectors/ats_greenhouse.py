from __future__ import annotations

from datetime import datetime

import httpx

from job_agent.connectors.base import get_json, html_to_text, parse_dt, structured_payload
from job_agent.schemas import RawOpportunity

API = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs"


class GreenhouseConnector:
    source_name = "greenhouse"
    schedule_cron = "0 */6 * * *"

    def __init__(self, boards: list[dict | str], client: httpx.AsyncClient | None = None):
        self.boards = [b if isinstance(b, dict) else {"token": b, "name": b} for b in boards]
        self._client = client

    async def fetch(self, since: datetime) -> list[RawOpportunity]:
        out: list[RawOpportunity] = []
        client = self._client or httpx.AsyncClient()
        try:
            for board in self.boards:
                try:
                    data = await get_json(client, API.format(token=board["token"]), {"content": "true"})
                except httpx.HTTPError:
                    continue
                for j in data.get("jobs", []):
                    updated = parse_dt(j.get("updated_at"))
                    if updated and updated < since:
                        continue
                    loc = (j.get("location") or {}).get("name")
                    out.append(RawOpportunity(
                        source=self.source_name, external_id=f"{board['token']}:{j['id']}",
                        url=j.get("absolute_url"),
                        raw_payload=structured_payload(
                            company=board.get("name", board["token"]), title=j.get("title", ""),
                            location=loc, jd_text=html_to_text(j.get("content", ""))),
                    ))
        finally:
            if self._client is None:
                await client.aclose()
        return out
