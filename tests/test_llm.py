"""Tests for ScoutLLM retry / fallback logic, using stub chat models (no network)."""
from __future__ import annotations

from dataclasses import replace

import pytest
from pydantic import BaseModel

from talent_scout.llm import LLMError, ScoutLLM


class Out(BaseModel):
    x: int


class StubModel:
    def __init__(self, script):
        self.script = list(script)  # items: Exception to raise, or value to return
        self.calls = 0

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_llm(settings, primary, fallback):
    llm = ScoutLLM(replace(settings, google_api_key="dummy"))
    llm.primary, llm.fallback = primary, fallback
    llm.throttle.min_interval_s = 0
    return llm


def test_malformed_then_corrected(settings):
    llm = make_llm(settings, StubModel([{"x": "not-int"}, {"x": 3}]), StubModel([]))
    ev: list[str] = []
    assert llm.structured(Out, "s", "u", label="t", events=ev).x == 3
    assert any("malformed" in e for e in ev)


def test_fallback_model_used_after_primary_fails(settings):
    llm = make_llm(settings, StubModel([ValueError("bad"), ValueError("bad")]), StubModel([Out(x=7)]))
    assert llm.structured(Out, "s", "u", label="t").x == 7


def test_daily_quota_switches_to_fallback_for_rest_of_run(settings):
    quota = RuntimeError("429 RESOURCE_EXHAUSTED You exceeded your current quota")
    primary = StubModel([quota])
    fallback = StubModel([Out(x=1), Out(x=2)])
    llm = make_llm(settings, primary, fallback)
    assert llm.structured(Out, "s", "u", label="a").x == 1
    assert llm.structured(Out, "s", "u", label="b").x == 2
    assert primary.calls == 1  # not called again after quota exhaustion


def test_all_attempts_fail_raises_llm_error(settings):
    llm = make_llm(settings, StubModel([ValueError(), ValueError()]), StubModel([ValueError()]))
    with pytest.raises(LLMError):
        llm.structured(Out, "s", "u", label="t")
