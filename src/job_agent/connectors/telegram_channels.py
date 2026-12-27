"""Read-only Telethon listener for public job channels. Skips if no session is configured."""
from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any

from job_agent.connectors.base import limiter_for, unstructured_payload
from job_agent.schemas import RawOpportunity
from job_agent.settings import Settings, get_settings

log = logging.getLogger(__name__)


class TelegramChannelsConnector:
    source_name = "telegram"
    schedule_cron = "*/30 * * * *"

    def __init__(self, channels: list[str], limit: int = 100, settings: Settings | None = None,
                 client: Any | None = None):
        self.channels, self.limit, self._client = channels, limit, client
        self.settings = settings or get_settings()

    def _configured(self) -> bool:
        s = self.settings
        return bool(s.telegram_api_id and s.telegram_api_hash
                    and os.path.exists(s.telegram_session_path + ".session"))

    async def fetch(self, since: datetime) -> list[RawOpportunity]:
        if not self.channels:
            return []
        client = self._client
        if client is None:
            if not self._configured():
                log.warning("Telegram session not configured; skipping telegram source")
                return []
            from telethon import TelegramClient
            s = self.settings
            client = TelegramClient(s.telegram_session_path, s.telegram_api_id, s.telegram_api_hash)
        out: list[RawOpportunity] = []
        async with client:
            if not await client.is_user_authorized():
                log.warning("Telegram session not authorized; skipping telegram source")
                return []
            for ch in self.channels:
                async with limiter_for("telegram", 1, 1):
                    messages = [m async for m in client.iter_messages(ch, limit=self.limit)]
                for m in messages:
                    if m.date < since or not (m.message or "").strip():
                        continue
                    out.append(RawOpportunity(
                        source=self.source_name, external_id=f"{ch}:{m.id}", url=f"https://t.me/{ch}/{m.id}",
                        raw_payload=unstructured_payload(m.message, channel=ch)))
        return out
