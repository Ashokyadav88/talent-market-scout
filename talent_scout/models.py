"""Pydantic models.

Three families of models live here:

1. LLM output schemas  — what we ask Gemini to return via `with_structured_output`
   (RequestAssessment, SearchPlan, BroadenDecision, BatchAnalysis, BriefDraft).
2. Domain data          — Posting, Fact, MarketStats (computed in Python, never by the LLM).
3. The final brief      — MarketBrief and its parts. This is the JSON deliverable.

Design rule: the LLM writes words and makes judgement calls; every *number* in the
brief is computed in Python from real postings and carried in a `Fact`.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]
WorkMode = Literal["remote", "hybrid", "onsite", "any"]
Dimension = Literal["demand", "compensation", "skills", "other"]


# --------------------------------------------------------------------------- #
# 1. LLM output schemas
# --------------------------------------------------------------------------- #
class RequestAssessment(BaseModel):
    """Intake + the "Request clear?" decision, produced in a single LLM call."""

    role: str = Field(description="Best normalised job title, e.g. 'Software Engineer'. Empty if unknown.")
    location: str = Field(description="Location as the user means it, e.g. 'Austin, Texas'. Empty if unknown.")
    country_code: str = Field(description="Two-letter Adzuna country code (us, gb, in, de, ...). Empty if unknown.")
    seniority: str | None = Field(default=None, description="e.g. junior, mid, senior, lead. Null if not given.")
    work_mode: WorkMode = Field(default="any", description="remote, hybrid, onsite or any.")
    currency: str | None = Field(default=None, description="ISO currency the user asked for, if any.")
    is_clear: bool = Field(description="True only if role AND location are specific enough to search.")
    ambiguities: list[str] = Field(default_factory=list, description="What is ambiguous, if anything.")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted clarifying questions; empty if clear.")
    assumptions_if_unanswered: list[str] = Field(
        default_factory=list,
        description="The sensible defaults the agent would use if the user cannot clarify further.",
    )

    @field_validator("questions")
    @classmethod
    def _max_three(cls, v: list[str]) -> list[str]:
        return [q.strip() for q in v if q and q.strip()][:3]

    @field_validator("country_code")
    @classmethod
    def _lower(cls, v: str) -> str:
        return (v or "").strip().lower()


class SearchPlan(BaseModel):
    """The plan the user may approve or edit (second pause)."""

    title_variants: list[str] = Field(description="1-2 job-title search phrases, most common first.")
    location: str = Field(description="Adzuna 'where' value, e.g. 'Bangalore'. Empty = whole country.")
    country_code: str = Field(description="Two-letter Adzuna country code.")
    max_days_old: int = Field(default=30, ge=1, le=365, description="Only postings newer than this many days.")
    target_postings: int = Field(default=100, ge=10, le=500, description="How many unique postings to aim for.")
    broader_locations: list[str] = Field(
        default_factory=list,
        description="Wider locations to try if too few postings, narrowest first (e.g. 'Karnataka', '').",
    )
    rationale: str = Field(default="", description="One sentence explaining the plan.")

    @field_validator("title_variants")
    @classmethod
    def _clean_titles(cls, v: list[str]) -> list[str]:
        seen, out = set(), []
        for t in v:
            t = (t or "").strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        if not out:
            raise ValueError("at least one title variant is required")
        return out[:3]  # hard cap: each variant costs a jobs-API call

    @field_validator("country_code")
    @classmethod
    def _lower(cls, v: str) -> str:
        return (v or "").strip().lower()


class BroadenDecision(BaseModel):
    plan: SearchPlan
    what_changed: str = Field(description="One sentence: how the search was broadened and why.")


class PostingExtraction(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list, description="Canonical skill names, max 12.")
    salary_period: Literal["hour", "day", "week", "month", "year", "unknown"] = "unknown"
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unknown"] = "unknown"
    work_mode: Literal["remote", "hybrid", "onsite", "unknown"] = "unknown"


class BatchAnalysis(BaseModel):
    postings: list[PostingExtraction] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list, description="Up to 3 qualitative observations.")


class InsightDraft(BaseModel):
    dimension: Dimension
    text: str = Field(description="One specific finding. Only use numbers that appear in the cited facts.")
    fact_ids: list[str] = Field(description="IDs of the facts that support this insight.")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(description="4-7 insights.")
    job_title: str = Field(description="Suggested job-ad title.")
    outlook: OutlookRating
    outlook_reason: str = Field(description="One line explaining the outlook.")
    jd_tips: list[str] = Field(default_factory=list, description="Up to 3 short tips for the job description.")


# --------------------------------------------------------------------------- #
# 2. Domain data
# --------------------------------------------------------------------------- #
class Posting(BaseModel):
    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    description: str = ""
    url: str = ""
    created: datetime | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    contract_time: str | None = None
    contract_type: str | None = None
    category: str | None = None
    source_query: str = ""


class Fact(BaseModel):
    """A number computed in Python, with the postings behind it."""

    id: str
    dimension: Dimension
    statement: str
    n_postings: int
    confidence: Confidence
    confidence_reason: str
    evidence_ids: list[str] = Field(default_factory=list, description="Sample of posting IDs behind the fact.")
    data: dict = Field(default_factory=dict)


class SalaryStats(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    n_disclosed: int
    n_predicted_excluded: int
    disclosure_share: float
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    min: float | None = None
    max: float | None = None
    normalisation_notes: list[str] = Field(default_factory=list)


class MarketStats(BaseModel):
    n_analysed: int
    reported_total: int | None = None
    share_last_7_days: float | None = None
    share_last_30_days: float | None = None
    median_age_days: float | None = None
    top_employers: list[tuple[str, int]] = Field(default_factory=list)
    top_titles: list[tuple[str, int]] = Field(default_factory=list)
    top_skills: list[tuple[str, int]] = Field(default_factory=list)
    work_mode_counts: dict[str, int] = Field(default_factory=dict)
    seniority_counts: dict[str, int] = Field(default_factory=dict)
    salary: SalaryStats | None = None
    salary_values: list[float] = Field(default_factory=list, description="Annualised disclosed salaries (charts).")


# --------------------------------------------------------------------------- #
# 3. Final brief
# --------------------------------------------------------------------------- #
class Insight(BaseModel):
    dimension: Dimension
    text: str
    confidence: Confidence
    n_postings: int
    fact_ids: list[str]


class SalaryBand(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    low: float | None
    high: float | None
    basis: str


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand
    top_skills: list[str]
    jd_tips: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class SearchAttempt(BaseModel):
    attempt: int
    plan_summary: str
    tool_calls: list[dict] = Field(default_factory=list)
    new_unique_postings: int = 0
    relevant_total: int = 0
    note: str = ""


class RunNotes(BaseModel):
    questions_and_answers: list[QA] = Field(default_factory=list)
    plan_review: str = "not requested"
    search_attempts: list[SearchAttempt] = Field(default_factory=list)
    broadening_retries_used: int = 0
    stopped_with_too_few_postings: bool = False
    postings_fetched_unique: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    analysis_batches: int = 0
    assumptions: list[str] = Field(default_factory=list)
    data_limitations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    llm_events: list[str] = Field(default_factory=list)
    confidence_rules: str = ""


class MarketBrief(BaseModel):
    role: str
    location: str
    country_code: str
    currency: str
    generated_at: datetime
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    facts: list[Fact]
    market_stats: MarketStats
