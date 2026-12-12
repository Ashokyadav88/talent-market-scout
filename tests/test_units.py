"""Unit tests for deterministic analysis, the Adzuna client and the LangChain tool."""
from __future__ import annotations

from datetime import datetime, timezone

import httpx
from conftest import FakeAdzuna, make_raw_posting

from talent_scout.adzuna import AdzunaClient, parse_adzuna_result
from talent_scout.analysis import (annualise, canonical_skill, compute_stats, confidence_for, dedupe,
                                   is_relevant, percentile)
from talent_scout.brief import unverified_numbers
from talent_scout.models import Posting, PostingExtraction
from talent_scout.tools import ToolSink, make_search_tool


def P(i, **kw) -> Posting:
    return parse_adzuna_result(make_raw_posting(i, **kw))


# --- skills ------------------------------------------------------------------
def test_skill_variants_merge():
    assert canonical_skill("Postgres") == canonical_skill("PostgreSQL") == "PostgreSQL"
    assert canonical_skill("JS") == "JavaScript"
    assert canonical_skill("MS Excel") == "Excel"
    assert canonical_skill("python programming") == "Python"
    assert canonical_skill("Kafka") == canonical_skill("kafka")
    assert canonical_skill("") is None


# --- salary normalisation ----------------------------------------------------
def test_hourly_salary_is_annualised():
    p = P(1, salary=(25, 35))
    annual, period = annualise(p, "USD")
    assert period == "hour" and annual == 30 * 2080


def test_llm_period_hint_overrides_magnitude():
    p = P(1, salary=(5000, 7000))
    annual, period = annualise(p, "GBP", hint="month")
    assert period == "month" and annual == 6000 * 12


def test_implausible_salary_dropped_and_missing_salary_handled():
    assert annualise(P(1, salary=(1, 2)), "USD", hint="year") == (None, "implausible")
    assert annualise(P(2, salary=None), "USD") == (None, None)


def test_percentile_matches_numpy_linear():
    vals = [1.0, 2.0, 3.0, 4.0]
    assert percentile(vals, 0.25) == 1.75
    assert percentile(vals, 0.5) == 2.5


def test_stats_exclude_predicted_and_report_disclosure_share():
    posts = [P(i, salary=(100000, 120000)) for i in range(6)] + \
            [P(10 + i, salary=(90000, 90000), predicted="1") for i in range(3)] + \
            [P(20 + i, salary=None) for i in range(3)]
    stats, facts = compute_stats(posts, {}, "USD")
    assert stats.salary.n_disclosed == 6
    assert stats.salary.n_predicted_excluded == 3
    assert stats.salary.disclosure_share == 0.5
    assert stats.salary.median == 110000
    assert any(f.id == "F-comp-range" for f in facts)


def test_mixed_hourly_and_annual_in_one_sample():
    posts = [P(1, salary=(50, 50)), P(2, salary=(104000, 104000))]
    stats, _ = compute_stats(posts, {}, "USD")
    assert stats.salary.median == 104000  # 50/h * 2080 == 104000


def test_fx_conversion_applied():
    posts = [P(i, salary=(1000000, 1000000)) for i in range(5)]
    stats, _ = compute_stats(posts, {}, "INR", report_currency="USD", fx_rate=0.012)
    assert stats.salary.currency == "USD"
    assert stats.salary.median == 12000


# --- confidence --------------------------------------------------------------
def test_confidence_thresholds():
    assert confidence_for(30)[0] == "High"
    assert confidence_for(30, mixed=True)[0] == "Medium"
    assert confidence_for(10)[0] == "Medium"
    assert confidence_for(9)[0] == "Low"


# --- dedupe + relevance ------------------------------------------------------
def test_dedupe_by_id_and_fingerprint():
    a = P(1, company="Acme")
    b = P(1, company="Acme")  # same id
    c = P(2, company="Acme")  # same title/company/location, different id (cross-posted)
    d = P(3, company="Other")
    merged, added = dedupe({}, [a, b, c, d])
    assert added == 2 and set(merged) == {a.id, d.id}


def test_relevance_filter():
    assert is_relevant(P(1, title="Senior Data Analyst"), ["data analyst"])
    assert not is_relevant(P(2, title="Sales Executive"), ["data analyst"])
    assert is_relevant(P(3, title="Software Engineer II"), ["software engineer"])


# --- number traceability guard ----------------------------------------------
def test_unverified_numbers():
    assert unverified_numbers("SQL in 45 of 80 postings (56%)", ["SQL is requested in 45 of 80 postings (56%)"]) == set()
    assert unverified_numbers("SQL in 999 postings", ["SQL is requested in 45 of 80 postings"]) == {"999"}


# --- Adzuna client resilience ------------------------------------------------
def _client(settings, api, **kw):
    return AdzunaClient(settings, transport=httpx.MockTransport(api), backoff_s=0, use_cache=False, **kw)


def test_client_retries_rate_limit_then_succeeds(settings):
    api = FakeAdzuna({"X": [make_raw_posting(1)]}, fail_first=1)
    res = _client(settings, api).search("data analyst", "X", "in")
    assert res.error is None and len(res.postings) == 1
    assert len(api.requests) == 2


def test_client_gives_up_gracefully(settings):
    api = FakeAdzuna({}, always_status=503)
    res = _client(settings, api).search("x", "y", "us")
    assert res.postings == [] and "failed after 2 attempts" in res.error


def test_budget_counts_every_attempt_and_blocks_when_spent(settings):
    from dataclasses import replace
    s = replace(settings, adzuna_call_budget=3)
    api = FakeAdzuna({}, always_status=503)
    c = _client(s, api)
    c.search("a", "", "us")                 # 2 attempts (initial + 1 retry)
    c.search("b", "", "us")                 # 1 attempt left, then blocked
    res = c.search("c", "", "us")
    assert len(api.requests) == 3
    assert "budget exhausted" in res.error
    assert c.budget.used() == 3
    # Persisted: a brand-new client in a "new process" is also blocked.
    assert "budget exhausted" in _client(s, api).search("d", "", "us").error
    assert len(api.requests) == 3


def test_per_run_limit(settings):
    from dataclasses import replace
    s = replace(settings, max_api_calls_per_run=2)
    api = FakeAdzuna({"": [make_raw_posting(1)]})
    c = _client(s, api)
    for q in ("a", "b", "c"):
        res = c.search(q, "", "us")
    assert len(api.requests) == 2 and "per-run" in res.error


def test_cache_only_mode_makes_no_requests(settings):
    from dataclasses import replace
    s = replace(settings, adzuna_cache_only=True)
    api = FakeAdzuna({"": [make_raw_posting(1)]})
    res = AdzunaClient(s, transport=httpx.MockTransport(api), use_cache=True).search("zzz", "", "us")
    assert api.requests == [] and "cache-only" in res.error


def test_cache_key_is_case_insensitive(settings):
    api = FakeAdzuna({"Bangalore": [make_raw_posting(1)]})
    c = AdzunaClient(settings, transport=httpx.MockTransport(api), backoff_s=0, use_cache=True)
    c.search("Data Analyst", "Bangalore", "in")
    assert c.search("data analyst", "bangalore", "in").from_cache
    assert len(api.requests) == 1


def test_client_auth_error_not_retried(settings):
    api = FakeAdzuna({}, always_status=401)
    res = _client(settings, api).search("x", "y", "us")
    assert "401" in res.error and len(api.requests) == 1


def test_client_timeout(settings):
    def boom(request):
        raise httpx.ReadTimeout("slow", request=request)
    res = _client(settings, boom).search("x", "", "us")
    assert "ReadTimeout" in res.error


def test_client_rejects_unsupported_country_without_request(settings):
    api = FakeAdzuna({})
    res = _client(settings, api).search("x", "", "jp")
    assert "not supported" in res.error and api.requests == []


def test_secrets_never_in_error_messages(settings):
    api = FakeAdzuna({}, always_status=401)
    res = _client(settings, api).search("x", "", "us")
    assert settings.adzuna_app_key not in res.error


def test_cache_avoids_repeat_requests(settings):
    api = FakeAdzuna({"X": [make_raw_posting(1)]})
    c = AdzunaClient(settings, transport=httpx.MockTransport(api), backoff_s=0, use_cache=True)
    c.search("a", "X", "in")
    r2 = c.search("a", "X", "in")
    assert len(api.requests) == 1 and r2.from_cache


def test_malformed_record_skipped(settings):
    def handler(request):
        return httpx.Response(200, json={"count": 2, "results": [{"no_id": True}, make_raw_posting(5)]})
    res = _client(settings, handler).search("a", "", "us")
    assert len(res.postings) == 1


# --- LangChain tool ----------------------------------------------------------
def test_search_tool_is_a_langchain_tool_with_budget(settings):
    api = FakeAdzuna({"X": [make_raw_posting(i) for i in range(3)]})
    sink = ToolSink(max_calls=1)
    t = make_search_tool(_client(settings, api), sink)
    assert t.name == "search_jobs"
    assert {"what", "where", "country", "max_days_old", "page"} <= set(t.args)
    out = t.invoke({"what": "data analyst", "where": "X", "country": "in"})
    assert "Returned 3 postings" in out and len(sink.postings) == 3
    out2 = t.invoke({"what": "data analyst", "where": "X", "country": "in"})
    assert "budget" in out2 and len(api.requests) == 1


def test_recency_fact():
    posts = [P(i, days_old=2) for i in range(5)] + [P(10 + i, days_old=20) for i in range(5)]
    stats, facts = compute_stats(posts, {i.id: PostingExtraction(posting_id=i.id) for i in posts}, "USD",
                                 now=datetime.now(timezone.utc))
    assert stats.share_last_7_days == 0.5
