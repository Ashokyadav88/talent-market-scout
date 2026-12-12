"""LLM access layer.

Every LLM call in the graph goes through `ScoutLLM`, which gives us one place to
implement the "Retries or a fallback model when the LLM returns malformed output"
recommendation:

    attempt 1  primary model, `with_structured_output(Schema)`
    attempt 2  primary model again, with the validation error appended so the model
               can correct itself
    attempt 3  fallback model (a different, cheaper Gemini model)
    then       raise LLMError -> the calling node uses its deterministic fallback

Structured output here is Gemini's native JSON-schema mode driven by our Pydantic
classes: the response is validated into a Pydantic object, never regex-parsed from
free text.

Tests inject a fake implementing the same two methods, so the suite never calls
the network.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Protocol, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from .config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class LLMProtocol(Protocol):
    def structured(self, schema: type[T], system: str, user: str, *, label: str,
                   events: list[str] | None = None) -> T: ...
    def with_tools(self, tools: list, messages: list[BaseMessage]) -> AIMessage: ...
    events: list[str]


class _Throttle:
    """Keeps a minimum gap between LLM requests (Gemini free tier is ~10 req/min)."""

    def __init__(self, min_interval_s: float) -> None:
        self.min_interval_s = min_interval_s
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            gap = time.monotonic() - self._last
            if gap < self.min_interval_s:
                time.sleep(self.min_interval_s - gap)
            self._last = time.monotonic()


def _is_rate_limit(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return "429" in text or "resource_exhausted" in text or "resourceexhausted" in text or "quota" in text


def _is_quota_exhausted(exc: Exception) -> bool:
    """Daily / plan quota (waiting won't help) vs a per-minute rate limit (waiting will)."""
    text = str(exc).lower()
    return "perday" in text or "per day" in text or "exceeded your current quota" in text


def _short(exc: Exception) -> str:
    if _is_quota_exhausted(exc):
        return "quota exhausted (429)"
    if _is_rate_limit(exc):
        return "rate limited (429)"
    return f"{type(exc).__name__}: {str(exc)[:120]}"


class ScoutLLM:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        if not self.s.google_api_key:
            raise LLMError("GOOGLE_API_KEY is not set. Add it to .env (see .env.example).")
        from langchain_google_genai import ChatGoogleGenerativeAI

        def make(model: str) -> Any:
            return ChatGoogleGenerativeAI(
                model=model,
                google_api_key=self.s.google_api_key,
                # No temperature: current Gemini models use fixed sampling defaults and
                # ignore it. Consistency comes from schemas + low-ambiguity prompts instead.
                max_retries=2,         # SDK-level retry on transient network errors
                timeout=90,
            )

        self.primary = make(self.s.gemini_model)
        self.fallback = make(self.s.gemini_fallback_model)
        self.throttle = _Throttle(float(os.getenv("SCOUT_LLM_MIN_INTERVAL", "4")))
        self.events: list[str] = []
        self.calls = 0
        # Set when the primary model reports its quota is exhausted; from then on we go
        # straight to the fallback model instead of wasting calls and time on 429s.
        self.primary_exhausted = False

    # ------------------------------------------------------------------ #
    def _invoke(self, runnable: Any, messages: list[BaseMessage]) -> Any:
        for attempt in range(2):
            self.throttle.wait()
            self.calls += 1
            try:
                return runnable.invoke(messages)
            except Exception as exc:  # noqa: BLE001
                # Per-minute limit: wait once and retry. Daily quota: give up immediately.
                if _is_rate_limit(exc) and not _is_quota_exhausted(exc) and attempt == 0:
                    self.events.append("Gemini per-minute rate limit hit; waited 30s and retried")
                    time.sleep(30)
                    continue
                raise

    def _attempts(self, base: list[BaseMessage]) -> list[tuple[Any, list[BaseMessage] | None, str]]:
        fb = (self.fallback, base, self.s.gemini_fallback_model)
        if self.primary_exhausted:
            return [fb, (self.fallback, None, self.s.gemini_fallback_model)]
        return [(self.primary, base, self.s.gemini_model),
                (self.primary, None, self.s.gemini_model),  # messages filled with error feedback
                fb]

    def structured(self, schema: type[T], system: str, user: str, *, label: str,
                   events: list[str] | None = None) -> T:
        """Return a validated `schema` instance. Retry/fallback notes go to `events`
        (a per-node list) so they can be surfaced in the brief's run notes."""
        log = events if events is not None else self.events
        base: list[BaseMessage] = [SystemMessage(system), HumanMessage(user)]
        last_err = "unknown"
        i = 0
        for model, msgs, name in self._attempts(base):
            i += 1
            if model is self.primary and self.primary_exhausted:
                continue
            if msgs is None:
                msgs = base + [HumanMessage(
                    f"Your previous answer was invalid: {last_err[:500]}\n"
                    "Return ONLY a response that matches the required schema exactly.")]
            try:
                out = self._invoke(model.with_structured_output(schema), msgs)
                if out is None:
                    raise LLMError("model returned no structured output")
                if isinstance(out, dict):
                    out = schema.model_validate(out)
                if i > 1 or self.primary_exhausted:
                    log.append(f"{label}: answered by {name} (attempt {i})")
                return out
            except (ValidationError, LLMError, ValueError, TypeError, KeyError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                log.append(f"{label}: attempt {i} ({name}) returned malformed output")
            except Exception as exc:  # noqa: BLE001 - API errors: try the next option
                last_err = _short(exc)
                if model is self.primary and _is_quota_exhausted(exc):
                    self.primary_exhausted = True
                    log.append(f"{label}: {name} quota exhausted; switching to {self.s.gemini_fallback_model} "
                               "for the rest of the run")
                else:
                    log.append(f"{label}: attempt {i} ({name}) failed: {last_err}")
        raise LLMError(f"{label} failed: {last_err}")

    def with_tools(self, tools: list, messages: list[BaseMessage]) -> AIMessage:
        if not self.primary_exhausted:
            try:
                return self._invoke(self.primary.bind_tools(tools), messages)
            except Exception as exc:  # noqa: BLE001
                if _is_quota_exhausted(exc):
                    self.primary_exhausted = True
                self.events.append(f"tool-calling: primary model failed ({_short(exc)}); using fallback")
        return self._invoke(self.fallback.bind_tools(tools), messages)
