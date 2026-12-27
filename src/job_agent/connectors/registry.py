from __future__ import annotations

import yaml

from job_agent.connectors.ats_greenhouse import GreenhouseConnector
from job_agent.connectors.ats_lever_ashby import AshbyConnector, LeverConnector
from job_agent.connectors.base import BaseConnector
from job_agent.connectors.gmail_alerts import GmailAlertsConnector
from job_agent.connectors.hn_reddit import HNConnector, RedditConnector
from job_agent.connectors.telegram_channels import TelegramChannelsConnector

ALL_SOURCES = ["greenhouse", "lever", "ashby", "hn", "reddit", "gmail", "telegram"]
ALIASES = {"lever_ashby": ["lever", "ashby"]}


def load_sources_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_connectors(cfg: dict, names: list[str] | None = None) -> list[BaseConnector]:
    wanted: list[str] = []
    for n in names or ALL_SOURCES:
        wanted.extend(ALIASES.get(n, [n]))
    unknown = set(wanted) - set(ALL_SOURCES)
    if unknown:
        raise ValueError(f"Unknown sources: {sorted(unknown)}")
    c = lambda k: cfg.get(k) or {}  # noqa: E731
    factories = {
        "greenhouse": lambda: GreenhouseConnector(c("greenhouse").get("boards", [])),
        "lever": lambda: LeverConnector(c("lever").get("companies", [])),
        "ashby": lambda: AshbyConnector(c("ashby").get("boards", [])),
        "hn": lambda: HNConnector(c("hn").get("max_pages", 5)),
        "reddit": lambda: RedditConnector(c("reddit").get("subreddits", []), c("reddit").get("limit", 100)),
        "gmail": lambda: GmailAlertsConnector(c("gmail").get("query", ""), c("gmail").get("max_messages", 100)),
        "telegram": lambda: TelegramChannelsConnector(c("telegram").get("channels", []), c("telegram").get("limit", 100)),
    }
    return [factories[n]() for n in dict.fromkeys(wanted)]
