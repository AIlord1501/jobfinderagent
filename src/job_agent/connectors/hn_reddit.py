from __future__ import annotations

from datetime import datetime, timezone

import httpx

from job_agent.connectors.base import get_json, html_to_text, unstructured_payload
from job_agent.schemas import RawOpportunity
from job_agent.settings import Settings, get_settings

HN_SEARCH = "https://hn.algolia.com/api/v1/search_by_date"


class HNConnector:
    """Top-level comments of the latest 'Ask HN: Who is hiring?' thread (Algolia API)."""
    source_name = "hn"
    schedule_cron = "0 */12 * * *"

    def __init__(self, max_pages: int = 5, client: httpx.AsyncClient | None = None):
        self.max_pages, self._client = max_pages, client

    async def fetch(self, since: datetime) -> list[RawOpportunity]:
        client = self._client or httpx.AsyncClient()
        out: list[RawOpportunity] = []
        try:
            stories = await get_json(client, HN_SEARCH, {
                "tags": "story,author_whoishiring", "query": "Who is hiring", "hitsPerPage": 5})
            story = next((h for h in stories["hits"]
                          if (h.get("title") or "").lower().startswith("ask hn: who is hiring")), None)
            if story is None:
                return []
            sid = int(story["objectID"])
            for page in range(self.max_pages):
                data = await get_json(client, HN_SEARCH, {
                    "tags": f"comment,story_{sid}", "hitsPerPage": 200, "page": page,
                    "numericFilters": f"created_at_i>{int(since.timestamp())}"})
                for h in data["hits"]:
                    if h.get("parent_id") != sid or not h.get("comment_text"):
                        continue
                    out.append(RawOpportunity(
                        source=self.source_name, external_id=str(h["objectID"]),
                        url=f"https://news.ycombinator.com/item?id={h['objectID']}",
                        raw_payload=unstructured_payload(html_to_text(h["comment_text"]), author=h.get("author")),
                    ))
                if page + 1 >= data.get("nbPages", 0):
                    break
        finally:
            if self._client is None:
                await client.aclose()
        return out


class RedditConnector:
    """Read-only subreddit poller via asyncpraw. Skips if credentials are missing."""
    source_name = "reddit"
    schedule_cron = "0 */6 * * *"

    def __init__(self, subreddits: list[str], limit: int = 100, settings: Settings | None = None):
        self.subreddits, self.limit = subreddits, limit
        self.settings = settings or get_settings()

    async def fetch(self, since: datetime) -> list[RawOpportunity]:
        s = self.settings
        if not (s.reddit_client_id and s.reddit_client_secret):
            return []
        import asyncpraw
        out: list[RawOpportunity] = []
        async with asyncpraw.Reddit(client_id=s.reddit_client_id, client_secret=s.reddit_client_secret,
                                    user_agent=s.reddit_user_agent) as reddit:
            for name in self.subreddits:
                sub = await reddit.subreddit(name)
                async for post in sub.new(limit=self.limit):
                    created = datetime.fromtimestamp(post.created_utc, tz=timezone.utc)
                    if created < since:
                        continue
                    out.append(RawOpportunity(
                        source=self.source_name, external_id=post.id, url=f"https://reddit.com{post.permalink}",
                        raw_payload=unstructured_payload(f"{post.title}\n\n{post.selftext}", subreddit=name)))
        return out
