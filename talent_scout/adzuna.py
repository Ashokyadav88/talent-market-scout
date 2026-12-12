"""Adzuna jobs API client.

Robustness features (spec step 6, "Jobs API rate limits, timeouts and errors"):
  * timeouts on every request
  * retries with exponential backoff on 429 / 5xx / network errors
  * honours `Retry-After` when Adzuna sends one
  * a small on-disk cache (default 24 h) so re-running the same search during
    development or a demo does not burn free-tier quota
  * never raises to the caller for *expected* failures: returns a `SearchResult`
    with `error` set, so the graph can record it and carry on.

The client never logs the app_id / app_key.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .config import ADZUNA_COUNTRIES, Settings, get_settings
from .models import Posting

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


@dataclass
class SearchResult:
    postings: list[Posting] = field(default_factory=list)
    total_count: int | None = None
    error: str | None = None
    from_cache: bool = False


class CallBudget:
    """Persistent, cross-process counter of live Adzuna HTTP requests.

    The free tier is tiny, so every real request (first try, retry or extra page)
    is reserved here *before* it is sent. When the lifetime budget or the per-run
    budget is spent, no request is made and the search returns an error that the
    graph records in the brief's run notes.
    """

    def __init__(self, path: Path, limit: int) -> None:
        self.path = path
        self.limit = limit

    def used(self) -> int:
        try:
            return int(json.loads(self.path.read_text(encoding="utf-8")).get("live_calls", 0))
        except (OSError, ValueError, AttributeError):
            return 0

    def remaining(self) -> int:
        return max(0, self.limit - self.used())

    def try_reserve(self) -> bool:
        used = self.used()
        if used >= self.limit:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"live_calls": used + 1,
                                         "updated": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
        return True


class AdzunaClient:
    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.BaseTransport | None = None,
        max_attempts: int = 2,
        backoff_s: float = 1.5,
        use_cache: bool = True,
        budget: CallBudget | None = None,
    ) -> None:
        self.s = settings or get_settings()
        self._transport = transport
        self.max_attempts = max_attempts
        self.backoff_s = backoff_s
        self.use_cache = use_cache
        self.budget = budget or CallBudget(self.s.adzuna_usage_file, self.s.adzuna_call_budget)
        self.calls_made = 0  # real HTTP calls made by this client (= this run)

    # ------------------------------------------------------------------ #
    def search(
        self,
        what: str,
        where: str = "",
        country: str = "us",
        max_days_old: int = 30,
        page: int = 1,
        results_per_page: int = 50,
    ) -> SearchResult:
        country = (country or "").lower().strip()
        if country not in ADZUNA_COUNTRIES:
            return SearchResult(error=f"Country '{country}' is not supported by Adzuna "
                                      f"(supported: {', '.join(sorted(ADZUNA_COUNTRIES))}).")
        if not (self.s.adzuna_app_id and self.s.adzuna_app_key):
            return SearchResult(error="Adzuna credentials missing: set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env")

        params: dict[str, Any] = {
            "what": what.strip(),
            "results_per_page": max(1, min(int(results_per_page), 50)),
            "max_days_old": max(1, min(int(max_days_old), 365)),
            "sort_by": "date",
            "content-type": "application/json",
        }
        if where and where.strip():
            params["where"] = where.strip()
        page = max(1, int(page))

        cache_key = self._cache_key(country, page, params)
        if self.use_cache:
            cached = self._read_cache(cache_key)
            if cached is None:  # responses cached before keys were case-normalised
                cached = self._read_cache(self._cache_key(country, page, params, legacy=True))
            if cached is not None:
                return self._parse(cached, what, from_cache=True)
        if self.s.adzuna_cache_only:
            return SearchResult(error="cache-only mode: no cached response for this query, live call skipped")

        url = BASE_URL.format(country=country, page=page)
        auth = {"app_id": self.s.adzuna_app_id, "app_key": self.s.adzuna_app_key}
        last_error = "unknown error"
        for attempt in range(1, self.max_attempts + 1):
            if self.calls_made >= self.s.max_api_calls_per_run:
                return SearchResult(error=f"per-run Adzuna call limit ({self.s.max_api_calls_per_run}) reached; "
                                          "live call skipped")
            if not self.budget.try_reserve():
                return SearchResult(error=f"Adzuna call budget exhausted ({self.budget.limit} live calls); "
                                          "live call skipped. Raise ADZUNA_CALL_BUDGET only if you have quota")
            try:
                self.calls_made += 1
                with httpx.Client(timeout=self.s.http_timeout_s, transport=self._transport) as client:
                    resp = client.get(url, params={**params, **auth})
                if resp.status_code == 200:
                    payload = resp.json()
                    if self.use_cache:
                        self._write_cache(cache_key, payload)
                    return self._parse(payload, what)
                if resp.status_code in RETRYABLE_STATUS:
                    last_error = f"HTTP {resp.status_code}" + (" (rate limited)" if resp.status_code == 429 else "")
                    self._sleep(attempt, resp.headers.get("Retry-After"))
                    continue
                # 4xx other than 429: not worth retrying (bad params / bad key).
                hint = " — check ADZUNA_APP_ID/ADZUNA_APP_KEY" if resp.status_code in (401, 403) else ""
                return SearchResult(error=f"HTTP {resp.status_code}{hint}")
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                # Note: never include the exception text (it can contain the request URL with keys).
                last_error = f"{type(exc).__name__}"
                self._sleep(attempt, None)
            except ValueError:  # invalid JSON
                last_error = "invalid JSON from Adzuna"
                self._sleep(attempt, None)
        return SearchResult(error=f"Adzuna request failed after {self.max_attempts} attempts: {last_error}")

    # ------------------------------------------------------------------ #
    def _sleep(self, attempt: int, retry_after: str | None) -> None:
        if attempt >= self.max_attempts:
            return
        delay = self.backoff_s * (2 ** (attempt - 1))
        if retry_after:
            try:
                delay = max(delay, min(float(retry_after), 30.0))
            except ValueError:
                pass
        time.sleep(delay)

    @staticmethod
    def _parse(payload: dict, query: str, from_cache: bool = False) -> SearchResult:
        postings: list[Posting] = []
        for r in payload.get("results", []) or []:
            try:
                postings.append(parse_adzuna_result(r, query))
            except Exception:  # noqa: BLE001 - one malformed record must not sink the batch
                continue
        total = payload.get("count")
        return SearchResult(postings=postings, total_count=int(total) if isinstance(total, (int, float)) else None,
                            from_cache=from_cache)

    def _cache_key(self, country: str, page: int, params: dict, legacy: bool = False) -> str:
        """Key on the query only (never on credentials). Case-insensitive so that
        "Data Analyst" and "data analyst" share one cached response."""
        p = dict(params)
        if not legacy:
            p = {k: (" ".join(v.lower().split()) if isinstance(v, str) else v) for k, v in p.items()}
        raw = json.dumps({"c": country, "p": page, **p}, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    def _read_cache(self, key: str) -> dict | None:
        path: Path = self.s.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        if time.time() - path.stat().st_mtime > self.s.cache_ttl_hours * 3600:
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _write_cache(self, key: str, payload: dict) -> None:
        try:
            self.s.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.s.cache_dir / f"{key}.json").write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass


def _to_float(v: Any) -> float | None:
    try:
        f = float(v)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def parse_adzuna_result(r: dict, query: str = "") -> Posting:
    created = None
    if r.get("created"):
        try:
            created = datetime.fromisoformat(str(r["created"]).replace("Z", "+00:00"))
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
        except ValueError:
            created = None
    company = ((r.get("company") or {}).get("display_name") or "Unknown").strip() or "Unknown"
    return Posting(
        id=str(r["id"]),
        title=(r.get("title") or "").strip(),
        company=company,
        location=((r.get("location") or {}).get("display_name") or "").strip(),
        description=(r.get("description") or "").strip(),
        url=r.get("redirect_url") or "",
        created=created,
        salary_min=_to_float(r.get("salary_min")),
        salary_max=_to_float(r.get("salary_max")),
        salary_is_predicted=str(r.get("salary_is_predicted", "0")) == "1",
        contract_time=r.get("contract_time"),
        contract_type=r.get("contract_type"),
        category=(r.get("category") or {}).get("label"),
        source_query=query,
    )
