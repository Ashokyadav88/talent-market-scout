"""Central configuration.

All tunable numbers live here so they can be explained (and changed) in one
place. Secrets are read from the environment / a local `.env` file and are
never printed or logged.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# Adzuna operates country-specific endpoints. Each one returns salaries in the
# local currency, which is how we guarantee "one currency" per brief.
ADZUNA_COUNTRIES: dict[str, str] = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD",
    "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP",
    "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD",
    "pl": "PLN", "sg": "SGD", "us": "USD", "za": "ZAR",
}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    google_api_key: str | None
    adzuna_app_id: str | None
    adzuna_app_key: str | None
    gemini_model: str
    gemini_fallback_model: str
    # "Enough postings?" threshold: below this we broaden the search.
    min_postings: int
    # Default number of postings the planner aims for.
    target_postings: int
    # Hard cap on postings sent to analysis (protects quota + context window).
    max_postings: int
    # Spec: broaden "at most twice".
    max_fetch_retries: int
    # Postings per LLM analysis batch. Spec: >200 postings must be batched;
    # we batch earlier (default 50) because smaller batches are more reliable.
    batch_size: int
    # How many clarification rounds before we proceed on stated assumptions.
    max_clarify_rounds: int
    # Hard cap on Adzuna HTTP calls per fetch step (free-tier quota guard).
    max_api_calls_per_fetch: int
    # Hard cap on live Adzuna HTTP calls per whole run (all fetch attempts).
    max_api_calls_per_run: int
    # Lifetime cap on live Adzuna HTTP calls, persisted across processes in
    # `adzuna_usage_file`. Every HTTP attempt counts, including retries and pages.
    adzuna_call_budget: int
    # True -> never call Adzuna; serve cached responses only (zero-quota replays).
    adzuna_cache_only: bool
    http_timeout_s: float
    cache_ttl_hours: int
    cache_dir: Path
    memory_file: Path
    adzuna_usage_file: Path


def get_settings() -> Settings:
    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID"),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
        gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite"),
        min_postings=_env_int("SCOUT_MIN_POSTINGS", 30),
        target_postings=_env_int("SCOUT_TARGET_POSTINGS", 100),
        max_postings=_env_int("SCOUT_MAX_POSTINGS", 500),
        max_fetch_retries=_env_int("SCOUT_MAX_FETCH_RETRIES", 2),
        batch_size=_env_int("SCOUT_BATCH_SIZE", 50),
        max_clarify_rounds=_env_int("SCOUT_MAX_CLARIFY_ROUNDS", 2),
        max_api_calls_per_fetch=_env_int("SCOUT_MAX_API_CALLS_PER_FETCH", 3),
        max_api_calls_per_run=_env_int("SCOUT_MAX_API_CALLS_PER_RUN", 5),
        adzuna_call_budget=_env_int("ADZUNA_CALL_BUDGET", 15),
        adzuna_cache_only=os.getenv("ADZUNA_CACHE_ONLY", "0").strip().lower() in ("1", "true", "yes"),
        http_timeout_s=float(os.getenv("SCOUT_HTTP_TIMEOUT", "15")),
        # Long TTL by default: with a tiny quota, re-using a fetched response is
        # far better than re-fetching it. Postings are dated, so staleness is visible.
        cache_ttl_hours=_env_int("SCOUT_CACHE_TTL_HOURS", 24 * 30),
        cache_dir=ROOT / ".cache",
        memory_file=ROOT / ".data" / "memory.json",
        adzuna_usage_file=ROOT / ".data" / "adzuna_usage.json",
    )
