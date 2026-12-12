"""Shared test fixtures: a scripted fake LLM and a fake Adzuna backend.

No test touches the network or needs API keys.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from talent_scout.config import get_settings  # noqa: E402
from talent_scout.llm import LLMError  # noqa: E402
from talent_scout.models import (BatchAnalysis, BriefDraft, BroadenDecision, InsightDraft,  # noqa: E402
                                 PostingExtraction, RequestAssessment, SearchPlan)


def make_raw_posting(i: int, title="Data Analyst", company=None, salary=(800000, 1200000), predicted="0",
                     days_old=3, desc="We need SQL, Python, Power BI and Excel skills.", location="Bangalore"):
    created = (datetime.now(timezone.utc) - timedelta(days=days_old)).strftime("%Y-%m-%dT%H:%M:%SZ")
    r = {"id": str(1000 + i), "title": title, "company": {"display_name": company or f"Company {i}"},
         "location": {"display_name": location}, "description": desc, "redirect_url": f"https://example.com/{i}",
         "created": created, "salary_is_predicted": predicted, "category": {"label": "IT Jobs"},
         "contract_time": "full_time"}
    if salary:
        r["salary_min"], r["salary_max"] = salary
    return r


class FakeAdzuna:
    """httpx MockTransport handler. `pool` maps a 'where' value to a list of raw results.
    Can also simulate failures: `fail_first` HTTP 429s before succeeding, or `always_status`."""

    def __init__(self, pool: dict[str, list[dict]], fail_first: int = 0, always_status: int | None = None):
        self.pool = pool
        self.fail_first = fail_first
        self.always_status = always_status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.always_status:
            return httpx.Response(self.always_status, json={"error": "x"})
        if self.fail_first > 0:
            self.fail_first -= 1
            return httpx.Response(429, headers={"Retry-After": "0"}, json={})
        where = request.url.params.get("where", "")
        page = int(request.url.path.rstrip("/").split("/")[-1])
        per = int(request.url.params.get("results_per_page", 50))
        items = self.pool.get(where, [])
        chunk = items[(page - 1) * per: page * per]
        return httpx.Response(200, json={"count": len(items), "results": chunk})


class FakeLLM:
    """Implements the ScoutLLM interface with deterministic, scripted behaviour."""

    def __init__(self, *, clear_after_answers: bool = True, ambiguous_words=("engineer", "texas"),
                 broaden_to: str = "", fail_labels: tuple[str, ...] = (), tool_calls: bool = True):
        self.clear_after_answers = clear_after_answers
        self.ambiguous_words = ambiguous_words
        self.broaden_to = broaden_to
        self.fail_labels = fail_labels
        self.tool_calls = tool_calls
        self.events: list[str] = []
        self.calls: list[str] = []
        self._tool_turn = 0

    def structured(self, schema, system, user, *, label, events=None):
        self.calls.append(label)
        if any(label.startswith(f) for f in self.fail_labels):
            raise LLMError(f"{label} forced failure")
        if schema is RequestAssessment:
            req = user.split("\n")[0].lower()
            has_answers = "A: " in user
            ambiguous = any(w in req.split(",")[0].strip().split() and len(req.split(",")[0].split()) == 1
                            for w in self.ambiguous_words) or req.strip().endswith("texas")
            if "bangalore" in req:
                return RequestAssessment(role="Data Analyst", location="Bangalore", country_code="in",
                                         is_clear=True)
            if "zzz" in req:
                return RequestAssessment(role="Underwater Basket Weaver", location="Tiny Town", country_code="gb",
                                         is_clear=True)
            if ambiguous and not (has_answers and self.clear_after_answers):
                return RequestAssessment(role="Engineer", location="Texas", country_code="us", is_clear=False,
                                         ambiguities=["engineer type", "city"],
                                         questions=["Which kind of engineer: software, civil or mechanical?",
                                                    "The whole of Texas or a specific city?"])
            return RequestAssessment(role="Software Engineer", location="Austin, Texas", country_code="us",
                                     is_clear=True, assumptions_if_unanswered=["Any seniority"])
        if schema is SearchPlan:
            if "Data Analyst" in user:
                return SearchPlan(title_variants=["data analyst", "business analyst"], location="Bangalore",
                                  country_code="in", broader_locations=["Karnataka", ""])
            if "Basket" in user:
                return SearchPlan(title_variants=["underwater basket weaver"], location="Tiny Town",
                                  country_code="gb", broader_locations=["Region", ""])
            return SearchPlan(title_variants=["software engineer"], location="Austin", country_code="us",
                              broader_locations=["Texas", ""])
        if schema is BroadenDecision:
            import json
            plan = json.loads(user.split("Current plan:\n", 1)[1].split("\n\nResult:", 1)[0])
            plan["location"] = self.broaden_to
            return BroadenDecision(plan=SearchPlan.model_validate(plan), what_changed="Widened location")
        if schema is BatchAnalysis:
            import re
            ids = re.findall(r"\[posting_id=([^\]]+)\]", user)
            return BatchAnalysis(postings=[PostingExtraction(posting_id=i, skills=["SQL", "postgres", "Python"],
                                                             salary_period="year", seniority="mid",
                                                             work_mode="hybrid") for i in ids],
                                 observations=["Mostly IT services firms"])
        if schema is BriefDraft:
            return BriefDraft(
                summary="Demand is healthy for this role.",
                insights=[InsightDraft(dimension="demand", text="Demand is broad across employers.",
                                       fact_ids=["F-demand-volume"]),
                          InsightDraft(dimension="skills", text="SQL is requested in 999 postings.",  # bad number
                                       fact_ids=["F-skill-1"]),
                          InsightDraft(dimension="other", text="Ghost insight", fact_ids=["F-nope"])],
                job_title="Data Analyst", outlook="Competitive",
                outlook_reason="Many employers are hiring for the same profile.", jd_tips=["Lead with SQL"])
        raise AssertionError(f"unexpected schema {schema}")

    def with_tools(self, tools, messages):
        """Turn 1: call the tool once per title variant from the plan. Turn 2: stop."""
        import json
        if not self.tool_calls:
            return AIMessage(content="no tools")
        last = messages[-1]
        if last.type == "tool":
            return AIMessage(content="Done fetching.")
        plan = json.loads(messages[1].content.split("):\n", 1)[1].split("\n\nTarget", 1)[0])
        calls = [{"name": "search_jobs", "id": f"c{k}", "args": {"what": v, "where": plan["location"],
                                                                 "country": plan["country_code"],
                                                                 "max_days_old": plan["max_days_old"], "page": 1}}
                 for k, v in enumerate(plan["title_variants"])]
        return AIMessage(content="", tool_calls=calls)


@pytest.fixture
def settings(tmp_path):
    s = get_settings()
    # Tests must never touch the real quota counter or cache: everything goes to tmp_path.
    return replace(s, adzuna_app_id="test-id", adzuna_app_key="test-key", cache_dir=tmp_path / "cache",
                   memory_file=tmp_path / "memory.json", adzuna_usage_file=tmp_path / "usage.json",
                   adzuna_call_budget=10_000, adzuna_cache_only=False, max_api_calls_per_run=100,
                   max_api_calls_per_fetch=6, min_postings=30, batch_size=50, max_postings=500)


def make_session(settings, llm, fake_api, store=None):
    from talent_scout.adzuna import AdzunaClient
    from talent_scout.runner import ScoutSession
    client = AdzunaClient(settings, transport=httpx.MockTransport(fake_api), backoff_s=0, use_cache=False)
    return ScoutSession.create(llm=llm, client=client, settings=settings, store=store)
