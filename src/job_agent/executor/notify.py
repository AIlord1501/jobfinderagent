from __future__ import annotations

import logging
from pathlib import Path

import httpx

from job_agent.config import Settings, get_settings

log = logging.getLogger(__name__)


async def telegram_notify(text: str, photo_path: str | None = None, settings: Settings | None = None) -> bool:
    """Plain Bot API ping (alerts only; approvals go through the Graph A interrupt gate)."""
    s = settings or get_settings()
    if not (s.TELEGRAM_BOT_TOKEN and s.TELEGRAM_CHAT_ID):
        log.warning("Telegram not configured; NEEDS_HUMAN alert not sent: %s", text)
        return False
    base = f"https://api.telegram.org/bot{s.TELEGRAM_BOT_TOKEN}"
    async with httpx.AsyncClient(timeout=30) as c:
        if photo_path and Path(photo_path).exists():
            r = await c.post(f"{base}/sendPhoto", data={"chat_id": s.TELEGRAM_CHAT_ID, "caption": text[:1000]},
                             files={"photo": Path(photo_path).read_bytes()})
        else:
            r = await c.post(f"{base}/sendMessage", data={"chat_id": s.TELEGRAM_CHAT_ID, "text": text})
    return r.is_success
