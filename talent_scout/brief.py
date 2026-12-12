"""Assemble the final MarketBrief and render it as Markdown.

The LLM's `BriefDraft` supplies wording and judgement. This module:
  * drops insights that cite no valid fact,
  * sets each insight's confidence to the weakest cited fact and its posting count to
    the smallest cited fact (conservative: the claim is only as strong as its weakest part),
  * verifies that every number the LLM wrote appears in the cited facts; if not, the
    insight text is replaced by the facts' own statements (traceability guard),
  * builds the salary band and top skills directly from computed stats,
  * falls back to a fully deterministic brief if the LLM is unavailable.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

from .analysis import CONFIDENCE_RULES, fmt_money, weakest
from .models import (BriefDraft, Fact, HiringOutlook, Insight, MarketBrief, MarketStats, Recommendations,
                     RunNotes, SalaryBand)

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    out = set()
    for m in _NUM.findall(text or ""):
        v = m.replace(",", "").rstrip(".")
        try:
            f = float(v)
        except ValueError:
            continue
        out.add(f"{f:g}")
    return out


def unverified_numbers(text: str, allowed_sources: list[str]) -> set[str]:
    allowed: set[str] = set()
    for s in allowed_sources:
        allowed |= _numbers(s)
    return _numbers(text) - allowed


# --------------------------------------------------------------------------- #
def outlook_signals(stats: MarketStats, min_postings: int) -> dict:
    distinct = len(stats.top_employers)
    return {
        "relevant_postings_analysed": stats.n_analysed,
        "total_ads_reported_by_adzuna": stats.reported_total,
        "share_posted_last_7_days": stats.share_last_7_days,
        "distinct_employers_in_top10": distinct,
        "salary_disclosure_share": stats.salary.disclosure_share if stats.salary else None,
        "minimum_postings_for_reliable_analysis": min_postings,
    }


def heuristic_outlook(stats: MarketStats, min_postings: int) -> HiringOutlook:
    """Deterministic fallback when the LLM cannot write the brief."""
    total = stats.reported_total or stats.n_analysed
    recent = stats.share_last_7_days or 0
    if stats.n_analysed < min_postings and total < 100:
        return HiringOutlook(rating="Hard to fill",
                             reason=f"Only {total} matching ads found, suggesting a niche, specialised talent pool.")
    if total >= 500 and recent >= 0.3:
        return HiringOutlook(rating="Competitive",
                             reason=f"{total} live ads with {recent:.0%} posted in the last week: many employers "
                                    "are chasing the same profile.")
    return HiringOutlook(rating="Favourable",
                         reason=f"Demand is moderate ({total} ads) with no strong signs of talent scarcity.")


def _deterministic_summary(role: str, location: str, stats: MarketStats, facts: list[Fact]) -> str:
    parts = [f"We analysed {stats.n_analysed} relevant {role} postings in {location or 'the selected market'}."]
    by_id = {f.id: f for f in facts}
    if "F-comp-range" in by_id:
        parts.append(by_id["F-comp-range"].statement + ".")
    if stats.top_skills:
        parts.append("The most requested skills are " + ", ".join(s for s, _ in stats.top_skills[:3]) + ".")
    return " ".join(parts[:3])


def assemble_brief(
    *,
    role: str,
    location: str,
    country_code: str,
    currency: str,
    stats: MarketStats,
    facts: list[Fact],
    draft: BriefDraft | None,
    run_notes: RunNotes,
    min_postings: int,
) -> MarketBrief:
    by_id = {f.id: f for f in facts}
    insights: list[Insight] = []
    context_numbers = [role, location]

    if draft is not None:
        for d in draft.insights:
            cited = [by_id[i] for i in d.fact_ids if i in by_id]
            if not cited:
                run_notes.llm_events.append(f"Dropped insight citing unknown facts {d.fact_ids}: {d.text[:80]}")
                continue
            text = d.text.strip()
            bad = unverified_numbers(text, [f.statement for f in cited] + context_numbers)
            if bad:
                run_notes.llm_events.append(
                    f"Insight rewritten from facts: numbers {sorted(bad)} not found in cited facts")
                text = "; ".join(f.statement for f in cited) + "."
            insights.append(Insight(dimension=d.dimension, text=text,
                                    confidence=weakest([f.confidence for f in cited]),
                                    n_postings=min(f.n_postings for f in cited),
                                    fact_ids=[f.id for f in cited]))

    # Guarantee coverage of all three dimensions with deterministic insights.
    covered = {i.dimension for i in insights}
    for dim, fid in (("demand", "F-demand-volume"), ("compensation", "F-comp-range"),
                     ("compensation", "F-comp-disclosure"), ("skills", "F-skill-1")):
        if dim not in covered and fid in by_id:
            f = by_id[fid]
            insights.append(Insight(dimension=dim, text=f.statement + ".", confidence=f.confidence,
                                    n_postings=f.n_postings, fact_ids=[f.id]))
            covered.add(dim)

    summary = draft.summary.strip() if draft else ""
    if summary:
        bad = unverified_numbers(summary, [f.statement for f in facts] + context_numbers)
        if bad:
            run_notes.llm_events.append(f"Summary replaced: numbers {sorted(bad)} not found in any fact")
            summary = ""
    if not summary:
        summary = _deterministic_summary(role, location, stats, facts)

    sal = stats.salary
    if sal and sal.n_disclosed >= 5 and sal.p25 is not None:
        band = SalaryBand(currency=currency, low=sal.p25, high=sal.p75,
                          basis=f"Middle 50% (P25-P75) of {sal.n_disclosed} employer-disclosed, annualised salaries")
    elif sal and sal.n_disclosed >= 3:
        band = SalaryBand(currency=currency, low=sal.min, high=sal.max,
                          basis=f"Full range of only {sal.n_disclosed} disclosed salaries - directional only")
    else:
        n_d = sal.n_disclosed if sal else 0
        band = SalaryBand(currency=currency, low=None, high=None,
                          basis=f"Only {n_d} posting(s) disclose pay - too few to recommend a band. "
                                "Benchmark with a salary survey or ask the client for internal bands")

    if draft is not None:
        outlook = HiringOutlook(rating=draft.outlook, reason=draft.outlook_reason.strip())
        if unverified_numbers(outlook.reason, [f.statement for f in facts] + context_numbers):
            run_notes.llm_events.append("Outlook reason contained unverified numbers; kept rating, used rule-based reason")
            outlook.reason = heuristic_outlook(stats, min_postings).reason if \
                heuristic_outlook(stats, min_postings).rating == outlook.rating else \
                f"Rated {outlook.rating} from the demand, recency and pay signals in the facts."
        job_title = draft.job_title.strip() or role
        tips = [t for t in draft.jd_tips if not unverified_numbers(t, [f.statement for f in facts])][:3]
    else:
        outlook = heuristic_outlook(stats, min_postings)
        job_title = stats.top_titles[0][0] if stats.top_titles else role
        tips = []

    run_notes.confidence_rules = CONFIDENCE_RULES
    return MarketBrief(
        role=role, location=location, country_code=country_code, currency=currency,
        generated_at=datetime.now(timezone.utc), summary=summary, insights=insights,
        recommendations=Recommendations(job_title=job_title, salary_band=band,
                                        top_skills=[s for s, _ in stats.top_skills[:6]], jd_tips=tips),
        hiring_outlook=outlook, run_notes=run_notes, facts=facts, market_stats=stats,
    )


# --------------------------------------------------------------------------- #
def render_markdown(b: MarketBrief) -> str:
    cur = b.currency
    rn = b.run_notes
    L: list[str] = []
    L.append(f"# Talent Market Brief: {b.role} - {b.location or b.country_code.upper()}")
    L.append(f"_Generated {b.generated_at:%Y-%m-%d %H:%M} UTC from {rn.postings_analysed} live Adzuna postings "
             f"(country: {b.country_code.upper()}, currency: {cur})._\n")
    L.append(f"**Hiring outlook: {b.hiring_outlook.rating}** - {b.hiring_outlook.reason}\n")
    L.append("## Summary\n")
    L.append(b.summary + "\n")
    L.append("## Insights\n")
    L.append("| # | Dimension | Insight | Confidence | Postings |")
    L.append("|---|---|---|---|---|")
    for i, ins in enumerate(b.insights, 1):
        L.append(f"| {i} | {ins.dimension} | {ins.text.replace('|', '/')} | {ins.confidence} | {ins.n_postings} |")
    L.append("")
    r = b.recommendations
    L.append("## Recommendations\n")
    L.append(f"- **Suggested job title:** {r.job_title}")
    if r.salary_band.low is not None:
        L.append(f"- **Salary band (annual, {cur}):** {fmt_money(r.salary_band.low, cur)} - "
                 f"{fmt_money(r.salary_band.high, cur)}  \n  _{r.salary_band.basis}_")
    else:
        L.append(f"- **Salary band:** not available - {r.salary_band.basis}")
    L.append(f"- **Lead the job description with:** {', '.join(r.top_skills) or 'n/a'}")
    for t in r.jd_tips:
        L.append(f"- {t}")
    L.append("")
    s = b.market_stats
    L.append("## Market data\n")
    if s.top_employers:
        L.append("**Top hiring employers:** " + ", ".join(f"{e} ({c})" for e, c in s.top_employers[:8]))
    if s.top_skills:
        L.append("\n**Most requested skills (postings mentioning each):** "
                 + ", ".join(f"{k} ({c})" for k, c in s.top_skills[:12]))
    if s.salary:
        sal = s.salary
        L.append(f"\n**Pay:** {sal.n_disclosed} of {s.n_analysed} postings disclose salary "
                 f"({sal.disclosure_share:.0%}); median {fmt_money(sal.median, cur)}, "
                 f"P25-P75 {fmt_money(sal.p25, cur)} - {fmt_money(sal.p75, cur)} (annualised).")
        for n in sal.normalisation_notes:
            L.append(f"- {n}")
    L.append("")
    L.append("## Run notes\n")
    if rn.questions_and_answers:
        L.append("**Clarifying questions asked:**\n")
        for qa in rn.questions_and_answers:
            L.append(f"- Q: {qa.question}  \n  A: {qa.answer}")
    else:
        L.append("- No clarifying questions were needed (request was clear).")
    L.append(f"- Search plan review: {rn.plan_review}")
    L.append(f"- Search attempts: {len(rn.search_attempts)} (broadening retries used: {rn.broadening_retries_used} of 2)")
    for a in rn.search_attempts:
        L.append(f"  - Attempt {a.attempt}: {a.plan_summary} -> {a.new_unique_postings} new unique, "
                 f"{a.relevant_total} relevant in total. {a.note}")
    if rn.stopped_with_too_few_postings:
        L.append("- **Too few postings:** the retry limit was reached, so this brief is based on fewer postings "
                 "than our reliability threshold. Treat it as directional.")
    L.append(f"- Postings: {rn.postings_fetched_unique} unique fetched, {rn.postings_relevant} relevant, "
             f"{rn.postings_analysed} analysed in {rn.analysis_batches} batch(es).")
    for a in rn.assumptions:
        L.append(f"- Assumption: {a}")
    for d in rn.data_limitations:
        L.append(f"- Data limitation: {d}")
    for e in rn.errors:
        L.append(f"- Error handled: {e}")
    for e in rn.llm_events:
        L.append(f"- LLM note: {e}")
    L.append(f"- Confidence rules: {rn.confidence_rules}")
    L.append("")
    L.append("## Evidence (facts behind the insights)\n")
    L.append("| Fact | Statement | Postings | Confidence |")
    L.append("|---|---|---|---|")
    for f in b.facts:
        L.append(f"| {f.id} | {f.statement.replace('|', '/')} | {f.n_postings} | {f.confidence} |")
    return "\n".join(L) + "\n"
