"""The jobs API exposed as a LangChain tool.

`make_search_tool` returns a `@tool`-decorated function that is *bound to the model*
(`llm.bind_tools([search_jobs])`) in the fetch node. The model decides which title
variants, locations and pages to call it with.

Design choice: the tool returns a short text *summary* to the model (counts, sample
titles), while the full postings go into a side-channel `sink` list that the graph
node reads. Sending 50 full postings back into the chat would waste tokens and the
model only needs the summary to decide whether to page further.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.tools import tool

from .adzuna import AdzunaClient
from .models import Posting


@dataclass
class ToolSink:
    """Collects what the tool fetched during one fetch step."""

    postings: list[Posting] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    reported_total: int | None = None
    max_calls: int = 6

    @property
    def budget_left(self) -> int:
        return self.max_calls - len(self.calls)


def make_search_tool(client: AdzunaClient, sink: ToolSink):
    @tool
    def search_jobs(what: str, where: str = "", country: str = "us", max_days_old: int = 30,
                    page: int = 1) -> str:
        """Search live job postings on Adzuna.

        Args:
            what: Job title keywords, e.g. "data analyst". Use one title variant per call.
            where: City, region or state, e.g. "Bangalore" or "Texas". Empty string searches the whole country.
            country: Two-letter Adzuna country code: us, gb, in, de, fr, ca, au, nl, sg, za, etc.
            max_days_old: Only return postings newer than this many days (1-365).
            page: Results page (50 postings per page). Request page 2+ only if page 1 was full.
        """
        if sink.budget_left <= 0:
            return "Call budget for this step is used up; no request was made."
        res = client.search(what=what, where=where, country=country, max_days_old=max_days_old, page=page)
        call = {"what": what, "where": where, "country": country, "max_days_old": max_days_old, "page": page,
                "returned": len(res.postings), "total_available": res.total_count,
                "from_cache": res.from_cache, "error": res.error}
        sink.calls.append(call)
        if res.error:
            sink.errors.append(f"search_jobs({what!r}, {where!r}, page {page}): {res.error}")
            return f"ERROR: {res.error}"
        sink.postings.extend(res.postings)
        if res.total_count is not None and page == 1:
            sink.reported_total = max(sink.reported_total or 0, res.total_count)
        sample = "; ".join(f"{p.title} @ {p.company}" for p in res.postings[:5])
        return (f"Returned {len(res.postings)} postings (page {page}); about {res.total_count} available in total "
                f"for this query. Sample: {sample or 'none'}. Remaining call budget: {sink.budget_left}.")

    return search_jobs
