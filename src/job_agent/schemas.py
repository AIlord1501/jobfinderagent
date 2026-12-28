"""Pydantic schemas (also usable as litellm `response_format`)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

WorkMode = Literal["remote", "hybrid", "onsite", "unknown"]
ApplyType = Literal["web_form", "email", "easy_apply", "unknown"]


class RawOpportunity(BaseModel):
    source: str
    external_id: str
    raw_payload: dict[str, Any] = Field(default_factory=dict)
    url: str | None = None
    ingested_at: datetime | None = None


class NormalizedJob(BaseModel):
    """Flash extraction output. is_job_post=False for spam/recruiter noise/chatter."""
    is_job_post: bool = True
    company_norm: str = ""
    title_norm: str = ""
    location: str | None = None
    work_mode: WorkMode = "unknown"
    apply_type: ApplyType = "unknown"
    contact_target: str | None = None
    jd_text: str = ""
    min_yoe: int | None = None
    max_yoe: int | None = None


class FitRubric(BaseModel):
    """Scoring output. Overall score is 0-100."""
    skills_match: int = Field(ge=0, le=100)
    seniority_match: int = Field(ge=0, le=100)
    location_match: int = Field(ge=0, le=100)
    domain_match: int = Field(ge=0, le=100)
    fit_score: int = Field(ge=0, le=100)
    reasons: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)


class TailoringPlan(BaseModel):
    """The LLM may ONLY pick verified IDs from the master profile; no free text facts."""
    project_ids: list[str] = Field(default_factory=list)
    bullet_ids: list[str] = Field(default_factory=list)
    skill_emphasis: list[str] = Field(default_factory=list)

    def validate_against(self, profile: MasterProfile) -> None:
        """Raise ValueError if any selected ID is not in the master profile."""
        pids = {p.id for p in profile.projects}
        bids = {b.id for p in profile.projects for b in p.bullets}
        bad_p = [i for i in self.project_ids if i not in pids]
        bad_b = [i for i in self.bullet_ids if i not in bids]
        if bad_p or bad_b:
            raise ValueError(f"Unknown IDs (hallucination guard): projects={bad_p} bullets={bad_b}")


class Identity(BaseModel):
    full_name: str
    email: str
    phone: str | None = None
    location: str | None = None
    links: dict[str, str] = Field(default_factory=dict)


class Constraints(BaseModel):
    target_roles: list[str]
    locations: list[str]
    max_yoe: int
    company_blocklist: list[str] = Field(default_factory=list)


class Bullet(BaseModel):
    id: str
    text: str
    tags: list[str] = Field(default_factory=list)


class Project(BaseModel):
    id: str
    name: str
    tech_stack: list[str] = Field(default_factory=list)
    repo_url: str | None = None
    bullets: list[Bullet] = Field(default_factory=list)


class StandardAnswer(BaseModel):
    question: str
    answer: str


class MasterProfile(BaseModel):
    identity: Identity
    constraints: Constraints
    projects: list[Project]
    standard_answers: list[StandardAnswer] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> MasterProfile:
        pids = [p.id for p in self.projects]
        bids = [b.id for p in self.projects for b in p.bullets]
        if len(set(pids)) != len(pids) or len(set(bids)) != len(bids):
            raise ValueError("Project and bullet ids must be unique")
        return self

    @classmethod
    def load(cls, path: str) -> MasterProfile:
        import yaml
        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))


class SubmissionCheck(BaseModel):
    """Vision-model verdict on a form/confirmation screenshot."""
    submitted: bool = False          # a success/confirmation message is visible
    form_filled: bool = False        # form fields appear populated
    errors_visible: bool = False     # validation errors or captcha visible
    summary: str = ""


class AnswerResult(BaseModel):
    answer: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
