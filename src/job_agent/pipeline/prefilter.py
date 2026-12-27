"""Deterministic regex/location/seniority pre-filter (no LLM cost)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from job_agent.schemas import Constraints, NormalizedJob

SENIOR_RE = re.compile(
    r"\b(senior|sr\.?|staff|principal|lead|director|vp|head of|manager|architect|distinguished)\b", re.I)
YOE_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:-\s*\d{1,2}\s*)?(?:years?|yrs?)\b", re.I)


@dataclass
class PrefilterResult:
    passed: bool
    reason: str = ""


def _min_yoe_in_text(text: str) -> int | None:
    nums = [int(m.group(1)) for m in YOE_RE.finditer(text)]
    return min(nums) if nums else None


def _location_ok(text: str, c: Constraints) -> bool:
    if not text.strip():
        return True  # unknown location: let later stages decide
    low = text.lower()
    for loc in c.locations:
        if loc.lower() == "remote":
            if re.search(r"\bremote\b|\banywhere\b|\bwork from home\b", low):
                return True
        else:
            city = loc.split(",")[0].strip().lower()
            if city and city in low:
                return True
    return False


def _role_keywords(c: Constraints) -> set[str]:
    return {t for r in c.target_roles for t in re.findall(r"[a-z]+", r.lower()) if len(t) > 3}


def _blocked(text: str, c: Constraints) -> str | None:
    low = text.lower()
    for name in c.company_blocklist:
        if name.lower() in low:
            return name
    return None


def prefilter_text(text: str, c: Constraints) -> PrefilterResult:
    """Stage 1 for unstructured text (before any LLM call)."""
    if (b := _blocked(text, c)):
        return PrefilterResult(False, f"blocklist:{b}")
    kws = _role_keywords(c)
    low = text.lower()
    if kws and not any(k in low for k in kws):
        return PrefilterResult(False, "no_role_keyword")
    if not _location_ok(text, c):
        return PrefilterResult(False, "location")
    y = _min_yoe_in_text(text)
    if y is not None and y > c.max_yoe:
        return PrefilterResult(False, f"yoe:{y}")
    return PrefilterResult(True)


def prefilter_job(job: NormalizedJob, c: Constraints) -> PrefilterResult:
    """Stage 2 on normalized fields (structured sources or post-extraction)."""
    if (b := _blocked(job.company_norm, c)):
        return PrefilterResult(False, f"blocklist:{b}")
    if SENIOR_RE.search(job.title_norm):
        return PrefilterResult(False, "seniority")
    kws = _role_keywords(c)
    if kws and not any(k in job.title_norm.lower() for k in kws):
        return PrefilterResult(False, "role_mismatch")
    loc_text = " ".join(filter(None, [job.location, "remote" if job.work_mode == "remote" else ""]))
    if not _location_ok(loc_text, c):
        return PrefilterResult(False, "location")
    y = job.min_yoe if job.min_yoe is not None else _min_yoe_in_text(job.jd_text)
    if y is not None and y > c.max_yoe:
        return PrefilterResult(False, f"yoe:{y}")
    return PrefilterResult(True)
