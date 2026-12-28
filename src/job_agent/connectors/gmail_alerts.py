"""Gmail job-alert ingestion. LinkedIn/Wellfound are ingested ONLY via alert emails (no scraping)."""
from __future__ import annotations

import asyncio
import base64
import re
from datetime import datetime
from typing import Any

from selectolax.lexbor import LexborHTMLParser as HTMLParser

from job_agent.connectors.base import html_to_text, unstructured_payload
from job_agent.schemas import RawOpportunity
from job_agent.config import Settings, get_settings

# readonly for alert ingestion; compose for creating DRAFTS only (sending stays behind the HITL gate)
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly", "https://www.googleapis.com/auth/gmail.compose"]
JOB_LINK_RE = re.compile(r"/(?:comm/)?jobs/view/(\d+)|wellfound\.com/(?:jobs|l)/([\w-]+)")


def _walk_parts(payload: dict[str, Any]):
    yield payload
    for p in payload.get("parts", []) or []:
        yield from _walk_parts(p)


def _decode(data: str) -> str:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", errors="replace")


def extract_bodies(message: dict[str, Any]) -> tuple[str, str]:
    html_body = text_body = ""
    for part in _walk_parts(message.get("payload", {})):
        data = (part.get("body") or {}).get("data")
        if not data:
            continue
        if part.get("mimeType") == "text/html":
            html_body += _decode(data)
        elif part.get("mimeType") == "text/plain":
            text_body += _decode(data)
    return html_body, text_body


def parse_alert_email(msg_id: str, subject: str, html_body: str, text_body: str) -> list[RawOpportunity]:
    """One RawOpportunity per job link in an alert email; whole body for newsletters."""
    out: list[RawOpportunity] = []
    if html_body:
        tree = HTMLParser(html_body)
        seen: set[str] = set()
        for a in tree.css("a[href]"):
            m = JOB_LINK_RE.search(a.attributes.get("href") or "")
            if not m:
                continue
            job_key = m.group(1) or m.group(2)
            if job_key in seen:
                continue
            node, block = a, ""
            for _ in range(4):  # climb to a block containing company/location context
                if node.parent is None:
                    break
                node = node.parent
                block = node.text(separator="\n", strip=True)
                if len(block) > 60:
                    break
            if len(block) < 10:
                continue
            seen.add(job_key)
            href = a.attributes["href"]
            out.append(RawOpportunity(
                source="gmail", external_id=f"{msg_id}:{job_key}", url=href,
                raw_payload=unstructured_payload(f"{block}\nLink: {href}", subject=subject, gmail_msg_id=msg_id)))
    if not out:
        body = html_to_text(html_body) if html_body else text_body
        if body.strip():
            out.append(RawOpportunity(
                source="gmail", external_id=msg_id,
                raw_payload=unstructured_payload(f"{subject}\n\n{body}", subject=subject, gmail_msg_id=msg_id)))
    return out


def load_gmail_service(settings: Settings):
    """Build a Gmail API service from a saved OAuth token; None if not configured."""
    import os

    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    if not os.path.exists(settings.GMAIL_TOKEN_PATH):
        return None
    creds = Credentials.from_authorized_user_file(settings.GMAIL_TOKEN_PATH, SCOPES)
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            return None
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


class GmailAlertsConnector:
    source_name = "gmail"
    schedule_cron = "*/30 * * * *"

    def __init__(self, query: str, max_messages: int = 100, service: Any | None = None,
                 settings: Settings | None = None):
        self.query, self.max_messages = query, max_messages
        self._service = service
        self.settings = settings or get_settings()

    def _fetch_sync(self, since: datetime) -> list[RawOpportunity]:
        service = self._service or load_gmail_service(self.settings)
        if service is None:
            return []
        q = f"{self.query} after:{int(since.timestamp())}"
        msgs = service.users().messages().list(userId="me", q=q, maxResults=self.max_messages).execute()
        out: list[RawOpportunity] = []
        for ref in msgs.get("messages", []):
            msg = service.users().messages().get(userId="me", id=ref["id"], format="full").execute()
            headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}
            html_body, text_body = extract_bodies(msg)
            out.extend(parse_alert_email(ref["id"], headers.get("subject", ""), html_body, text_body))
        return out

    async def fetch(self, since: datetime) -> list[RawOpportunity]:
        return await asyncio.to_thread(self._fetch_sync, since)


def authorize_interactive(settings: Settings | None = None) -> None:
    """One-time OAuth flow (run locally via `cli auth-gmail`)."""
    from google_auth_oauthlib.flow import InstalledAppFlow
    s = settings or get_settings()
    creds = InstalledAppFlow.from_client_secrets_file(s.GOOGLE_CREDENTIALS_PATH, SCOPES).run_local_server(port=0)
    with open(s.GMAIL_TOKEN_PATH, "w") as f:
        f.write(creds.to_json())
