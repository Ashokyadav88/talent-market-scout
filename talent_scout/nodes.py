"""Graph nodes and routing functions.

Each node is a plain function `(state, runtime) -> partial state update`. LangGraph
merges the returned dict into the state (using the reducers declared in state.py)
and checkpoints it. Routing functions only *read* state and return the name of the
next node; that keeps every decision visible in the graph definition (graph.py).

Node map (see docs/ARCHITECTURE.md for the diagram):

  intake ──(clear?)──► plan ──(review?)──► review_plan ──► fetch ──(enough?)──► prepare_analysis
     ▲          │                                            ▲          │                 │ Send x N
     └─ clarify ◄┘ (interrupt #1)        (interrupt #2)       └─ broaden ◄┘          analyse_batch (parallel)
                                                                                          │
                                                                                     write_brief ──► END
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

from . import prompts
from .analysis import compute_stats, dedupe, is_relevant
from .brief import assemble_brief, outlook_signals, render_markdown
from .config import ADZUNA_COUNTRIES
from .fx import get_rate
from .llm import LLMError
from .memory import load_preferences, save_preferences
from .models import (BatchAnalysis, BriefDraft, BroadenDecision, Posting, PostingExtraction, QA,
                     RequestAssessment, RunNotes, SearchAttempt, SearchPlan)
from .state import BatchInput, ScoutContext, ScoutState
from .tools import ToolSink, make_search_tool

Rt = Runtime[ScoutContext]


def _qa_text(qa: list[dict]) -> str:
    if not qa:
        return "(none yet)"
    return "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in qa)


def _plan_summary(p: SearchPlan) -> str:
    where = p.location or f"all of {p.country_code.upper()}"
    return f"titles {p.title_variants} in '{where}' ({p.country_code}), last {p.max_days_old} days"


# =========================================================================== #
# Step 1 + decision 1: intake and "Request clear?"
# =========================================================================== #
def _fallback_assessment(request: str) -> RequestAssessment:
    """Used only if the LLM is unavailable: split "Role, Location"."""
    parts = [x.strip() for x in re.split(r",| in | - ", request, maxsplit=1) if x.strip()]
    role = parts[0] if parts else ""
    loc = parts[1] if len(parts) > 1 else ""
    return RequestAssessment(
        role=role, location=loc, country_code="", is_clear=False,
        ambiguities=["LLM unavailable; could not interpret the request automatically"],
        questions=["Which country should we search in (e.g. US, UK, India)?"] if role and loc
        else ["Please give the role and location, e.g. 'Data Analyst, Bangalore'."],
    )


def intake(state: ScoutState, runtime: Rt) -> dict:
    ctx = runtime.context
    s = ctx.settings
    prefs = state.get("preferences")
    if prefs is None:
        prefs = load_preferences(runtime.store, ctx.user_id)
    qa = state.get("qa", [])
    rounds = state.get("clarify_round", 0)
    events: list[str] = []
    errors: list[str] = []

    try:
        a = ctx.llm.structured(
            RequestAssessment, prompts.INTAKE_SYSTEM,
            prompts.INTAKE_USER.format(request=state["request"], preferences=json.dumps(prefs) or "{}",
                                       qa=_qa_text(qa)),
            label="intake", events=events)
    except LLMError as exc:
        errors.append(f"Intake LLM failed: {exc}")
        a = _fallback_assessment(state["request"])

    assumptions: list[str] = []
    # Deterministic guards on top of the LLM's judgement.
    if a.country_code not in ADZUNA_COUNTRIES:
        if a.is_clear and prefs.get("country_code") in ADZUNA_COUNTRIES:
            assumptions.append(f"Country not recognised; used remembered country {prefs['country_code'].upper()}")
            a.country_code = prefs["country_code"]
        else:
            a.is_clear = False
            if not a.questions:
                a.questions = ["Which country is this role in? (We support US, UK, India, Canada, Australia, "
                               "Germany, France, Netherlands, Singapore and others.)"]
    if not a.role.strip() or not a.location.strip():
        a.is_clear = False
        if not a.questions:
            a.questions = ["What role are you hiring for, and in which city or region?"]

    # Vague answers must not loop forever: after N rounds, proceed on assumptions.
    if not a.is_clear and rounds >= s.max_clarify_rounds:
        a.is_clear = True
        if a.country_code not in ADZUNA_COUNTRIES:
            a.country_code = prefs.get("country_code") or "us"
        a.role = a.role.strip() or state["request"].split(",")[0].strip() or "Unknown role"
        assumptions.append(f"Request still ambiguous after {rounds} clarification round(s); proceeding with "
                           f"role '{a.role}', location '{a.location or 'whole country'}', "
                           f"country {a.country_code.upper()}")
    if a.is_clear:
        assumptions.extend(a.assumptions_if_unanswered)

    local_ccy = ADZUNA_COUNTRIES.get(a.country_code, "USD")
    currency = (a.currency or prefs.get("currency") or local_ccy).upper()
    if not a.currency and prefs.get("currency") and prefs["currency"].upper() != local_ccy:
        assumptions.append(f"Reporting pay in {currency} (your remembered currency preference)")

    return {
        "preferences": prefs,
        "role": a.role.strip(), "location": a.location.strip(), "country_code": a.country_code,
        "currency": currency, "seniority": a.seniority, "work_mode": a.work_mode,
        "is_clear": a.is_clear,
        "pending_questions": [] if a.is_clear else (a.questions or ["Could you clarify the role and location?"]),
        "assumptions": assumptions if a.is_clear else [],
        "llm_events": events, "errors": errors,
    }


def route_after_intake(state: ScoutState) -> str:
    """Decision 1: Request clear?  yes -> plan, no -> clarify (pause)."""
    return "plan" if state.get("is_clear") else "clarify"


# =========================================================================== #
# Step 2: human-in-the-loop clarification (interrupt #1)
# =========================================================================== #
def _normalise_answers(questions: list[str], resume: Any) -> list[dict]:
    if isinstance(resume, dict):
        answers = [str(resume.get(q) or resume.get(str(i)) or "") for i, q in enumerate(questions)]
        if not any(answers) and "answer" in resume:
            answers = [str(resume["answer"])] + [""] * (len(questions) - 1)
    elif isinstance(resume, list):
        answers = [str(x) for x in resume] + [""] * len(questions)
    else:
        answers = [str(resume or "")] + [""] * (len(questions) - 1)
        if len(questions) > 1 and answers[0]:
            # One free-text answer to several questions: attach it to all of them.
            return [{"question": " / ".join(questions), "answer": answers[0].strip()}]
    return [{"question": q, "answer": (a or "").strip() or "(no answer)"} for q, a in zip(questions, answers)]


def clarify(state: ScoutState) -> dict:
    """Pause the graph and wait for the user.

    `interrupt()` saves the state via the checkpointer and stops the run. The caller
    later invokes the graph with `Command(resume=<answers>)` on the same thread_id;
    LangGraph re-runs this node from the top and `interrupt()` now *returns* the
    answers instead of pausing. Nothing before `interrupt()` has side effects, so
    re-running it is safe.
    """
    questions = state.get("pending_questions") or ["Could you clarify the role and location?"]
    resume = interrupt({"type": "clarify", "questions": questions, "request": state["request"],
                        "round": state.get("clarify_round", 0) + 1})
    return {"qa": _normalise_answers(questions, resume),
            "clarify_round": state.get("clarify_round", 0) + 1,
            "pending_questions": []}


# =========================================================================== #
# Step 3: plan, optional plan review (interrupt #2), fetch, broaden
# =========================================================================== #
def plan(state: ScoutState, runtime: Rt) -> dict:
    ctx = runtime.context
    events: list[str] = []
    try:
        p = ctx.llm.structured(
            SearchPlan, prompts.PLAN_SYSTEM.format(target=ctx.settings.target_postings),
            prompts.PLAN_USER.format(role=state["role"], location=state["location"],
                                     country=state["country_code"], seniority=state.get("seniority") or "any",
                                     work_mode=state.get("work_mode", "any"), qa=_qa_text(state.get("qa", [])),
                                     assumptions="; ".join(state.get("assumptions", [])) or "none"),
            label="plan", events=events)
        p.country_code = state["country_code"]  # never let the planner switch country
    except LLMError as exc:
        events.append(f"plan: LLM failed, using default plan ({exc})")
        p = SearchPlan(title_variants=[state["role"]], location=state["location"],
                       country_code=state["country_code"], target_postings=ctx.settings.target_postings,
                       broader_locations=[""], rationale="Default plan (planner unavailable).")
    p.target_postings = min(p.target_postings, ctx.settings.max_postings)
    return {"plan": p.model_dump(), "fetch_attempt": 1, "plan_review": "not requested", "llm_events": events}


def route_after_plan(state: ScoutState) -> str:
    return "review_plan" if state.get("review_plan") else "fetch"


def review_plan(state: ScoutState) -> dict:
    """Second pause: the user approves or edits the search plan before any API call.

    Resume with `{"action": "approve"}` or `{"action": "edit", "plan": {...}}`.
    An invalid edited plan is rejected and the original kept (recorded in run notes).
    """
    resume = interrupt({"type": "plan_review", "plan": state["plan"]})
    if isinstance(resume, dict) and resume.get("action") == "edit" and resume.get("plan"):
        try:
            edited = SearchPlan.model_validate({**state["plan"], **resume["plan"]})
            return {"plan": edited.model_dump(), "plan_review": f"edited by user: {_plan_summary(edited)}"}
        except Exception as exc:  # noqa: BLE001
            return {"plan_review": "user edit was invalid, original plan kept",
                    "errors": [f"Invalid plan edit: {exc}"]}
    return {"plan_review": "approved by user"}


def _fallback_fetch(tool, p: SearchPlan, sink: ToolSink) -> None:
    """If the model cannot drive the tool, call it directly once per title variant."""
    for v in p.title_variants:
        if sink.budget_left <= 0:
            break
        tool.invoke({"what": v, "where": p.location, "country": p.country_code, "max_days_old": p.max_days_old,
                     "page": 1})


def fetch(state: ScoutState, runtime: Rt) -> dict:
    """Tool calling: the model is bound to `search_jobs` and decides the calls."""
    ctx = runtime.context
    s = ctx.settings
    p = SearchPlan.model_validate(state["plan"])
    attempt = state.get("fetch_attempt", 1)
    sink = ToolSink(max_calls=s.max_api_calls_per_fetch)
    tool = make_search_tool(ctx.client, sink)
    events: list[str] = []
    errors: list[str] = []

    messages = [SystemMessage(prompts.FETCH_SYSTEM.format(budget=sink.max_calls)),
                HumanMessage(prompts.FETCH_USER.format(attempt=attempt, plan=p.model_dump_json(indent=1),
                                                       target=p.target_postings))]
    try:
        for _ in range(4):  # at most 4 model turns per fetch step
            ai = ctx.llm.with_tools([tool], messages)
            messages.append(ai)
            if not ai.tool_calls:
                break
            for tc in ai.tool_calls:
                if tc["name"] != "search_jobs":
                    out = f"Unknown tool {tc['name']}"
                else:
                    args = {**tc["args"], "country": p.country_code}  # guard: keep the plan's country
                    out = tool.invoke(args)
                messages.append(ToolMessage(content=str(out), tool_call_id=tc["id"]))
            if sink.budget_left <= 0:
                break
        if not sink.calls:
            events.append("fetch: model made no tool calls; called the tool directly for each title variant")
            _fallback_fetch(tool, p, sink)
    except Exception as exc:  # noqa: BLE001 - LLM failure must not stop data gathering
        events.append(f"fetch: tool-calling LLM failed ({type(exc).__name__}); called the tool directly")
        _fallback_fetch(tool, p, sink)

    errors.extend(sink.errors)
    existing = {k: Posting.model_validate(v) for k, v in (state.get("postings") or {}).items()}
    merged, added = dedupe(existing, sink.postings)
    variants = p.title_variants + [state["role"]]
    relevant = [pid for pid, post in merged.items() if is_relevant(post, variants)]
    ok = any(not c["error"] for c in sink.calls)

    att = SearchAttempt(attempt=attempt, plan_summary=_plan_summary(p), tool_calls=sink.calls,
                        new_unique_postings=added, relevant_total=len(relevant),
                        note="" if ok else "all API calls failed")
    return {
        "postings": {k: v.model_dump(mode="json") for k, v in merged.items()},
        "relevant_ids": relevant,
        "reported_total": max(state.get("reported_total") or 0, sink.reported_total or 0) or None,
        "search_attempts": [att.model_dump()],
        "last_fetch_had_success": ok,
        "errors": errors, "llm_events": events,
    }


def route_after_fetch(state: ScoutState, runtime: Rt) -> str:
    """Decision 2: Enough postings?  enough -> analyse; too few -> broaden (max 2 retries)."""
    s = runtime.context.settings
    n_relevant = len(state.get("relevant_ids", []))
    retries_used = state.get("fetch_attempt", 1) - 1
    if n_relevant >= s.min_postings:
        return "prepare_analysis"
    if retries_used >= s.max_fetch_retries:
        return "prepare_analysis"  # continue with what we have; the brief says so
    if not state.get("last_fetch_had_success") and not state.get("postings"):
        # The API itself is failing (bad key, outage): broadening cannot help.
        return "prepare_analysis"
    return "broaden"


def broaden(state: ScoutState, runtime: Rt) -> dict:
    ctx = runtime.context
    s = ctx.settings
    p = SearchPlan.model_validate(state["plan"])
    retry = state.get("fetch_attempt", 1)
    events: list[str] = []
    try:
        d = ctx.llm.structured(
            BroadenDecision, prompts.BROADEN_SYSTEM,
            prompts.BROADEN_USER.format(plan=p.model_dump_json(indent=1), relevant=len(state.get("relevant_ids", [])),
                                        minimum=s.min_postings, retry=retry, max_retries=s.max_fetch_retries,
                                        calls=json.dumps(state.get("search_attempts", [])[-1:], default=str)[:1500]),
            label="broaden", events=events)
        new = d.plan
        new.country_code = p.country_code
        note = d.what_changed
    except LLMError:
        # Deterministic broadening ladder: wider location, then longer window.
        new = p.model_copy(deep=True)
        if p.broader_locations:
            new.location = p.broader_locations[0]
            new.broader_locations = p.broader_locations[1:]
            note = f"Widened location to '{new.location or 'whole country'}'"
        else:
            new.location = ""
            new.max_days_old = min(90, p.max_days_old * 2)
            note = f"Searched the whole country over {new.max_days_old} days"
    if new.model_dump() == p.model_dump():  # the LLM returned the same plan: force a change
        new.max_days_old = min(365, p.max_days_old * 2)
        new.location = p.broader_locations[0] if p.broader_locations else ""
        note = "Forced broadening (location widened, date window doubled)"
    return {"plan": new.model_dump(), "fetch_attempt": retry + 1,
            "assumptions": [f"Search broadened (retry {retry}): {note}"], "llm_events": events}


# =========================================================================== #
# Step 4: batched, parallel analysis via Send
# =========================================================================== #
def prepare_analysis(state: ScoutState, runtime: Rt) -> dict:
    """Select the postings to analyse and decide the number of batches."""
    s = runtime.context.settings
    ids = state.get("relevant_ids", [])
    n_batches = (min(len(ids), s.max_postings) + s.batch_size - 1) // s.batch_size if ids else 0
    return {"n_batches": n_batches}


def _selected_postings(state: ScoutState, max_postings: int) -> list[Posting]:
    posts = [Posting.model_validate(state["postings"][i]) for i in state.get("relevant_ids", [])
             if i in state.get("postings", {})]
    posts.sort(key=lambda p: p.created or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return posts[:max_postings]


def fan_out_batches(state: ScoutState, runtime: Rt):
    """Conditional edge that returns `Send` objects: one parallel `analyse_batch` task per
    batch. Each Send carries only its own slice of postings (a private BatchInput),
    which is what keeps each LLM call inside the context window."""
    s = runtime.context.settings
    posts = _selected_postings(state, s.max_postings)
    if not posts:
        return "write_brief"
    batches = [posts[i:i + s.batch_size] for i in range(0, len(posts), s.batch_size)]
    return [Send("analyse_batch", BatchInput(batch_no=i + 1, n_batches=len(batches), role=state["role"],
                                             location=state["location"], currency=state["currency"],
                                             postings=[p.model_dump(mode="json") for p in b]))
            for i, b in enumerate(batches)]


def _posting_for_llm(p: Posting) -> str:
    sal = "not stated"
    if p.salary_min or p.salary_max:
        sal = f"{p.salary_min or '?'} - {p.salary_max or '?'}" + (" (Adzuna estimate)" if p.salary_is_predicted else "")
    return (f"[posting_id={p.id}] {p.title} | {p.company} | {p.location} | salary: {sal} | "
            f"contract: {p.contract_time or '?'}\n{p.description[:700]}")


def analyse_batch(batch: BatchInput, runtime: Rt) -> dict:
    ctx = runtime.context
    posts = [Posting.model_validate(x) for x in batch["postings"]]
    events: list[str] = []
    try:
        res = ctx.llm.structured(
            BatchAnalysis, prompts.ANALYSE_SYSTEM,
            prompts.ANALYSE_USER.format(role=batch["role"], location=batch["location"], currency=batch["currency"],
                                        batch_no=batch["batch_no"], n_batches=batch["n_batches"],
                                        postings="\n\n".join(_posting_for_llm(p) for p in posts)),
            label=f"analyse batch {batch['batch_no']}", events=events)
        valid_ids = {p.id for p in posts}
        extractions = [e.model_dump() for e in res.postings if e.posting_id in valid_ids]
        missing = len(valid_ids) - len({e["posting_id"] for e in extractions})
        if missing:
            events.append(f"analyse batch {batch['batch_no']}: {missing} postings not returned by the LLM; "
                          "keyword skill scan used for them")
        return {"batch_results": [{"batch_no": batch["batch_no"], "extractions": extractions,
                                   "observations": res.observations[:3], "ok": True}],
                "llm_events": events}
    except LLMError as exc:
        return {"batch_results": [{"batch_no": batch["batch_no"], "extractions": [], "observations": [],
                                   "ok": False}],
                "errors": [f"Batch {batch['batch_no']} analysis failed; keyword skill scan used instead ({exc})"],
                "llm_events": events}


# =========================================================================== #
# Step 5: merge batches, compute stats, write the structured brief
# =========================================================================== #
def write_brief(state: ScoutState, runtime: Rt) -> dict:
    ctx = runtime.context
    s = ctx.settings
    posts = _selected_postings(state, s.max_postings)
    extractions = {e["posting_id"]: PostingExtraction.model_validate(e)
                   for r in state.get("batch_results", []) for e in r["extractions"]}
    observations = [o for r in sorted(state.get("batch_results", []), key=lambda r: r["batch_no"])
                    for o in r["observations"]]

    local_ccy = ADZUNA_COUNTRIES.get(state["country_code"], "USD")
    report_ccy = state.get("currency") or local_ccy
    assumptions = list(state.get("assumptions", []))
    rate = 1.0
    if report_ccy != local_ccy:
        r, note = get_rate(local_ccy, report_ccy)
        if r is None:
            report_ccy = local_ccy
        else:
            rate = r
        assumptions.append(note)

    stats, facts = compute_stats(posts, extractions, local_ccy, state.get("reported_total"),
                                 report_currency=report_ccy, fx_rate=rate)

    attempts = [SearchAttempt.model_validate(a) for a in state.get("search_attempts", [])]
    n_relevant = len(state.get("relevant_ids", []))
    too_few = n_relevant < s.min_postings
    limitations = ["Adzuna returns a ~500-character description snippet, so skills mentioned only in the full "
                   "ad text can be missed",
                   "Salaries marked by Adzuna as estimated are excluded; only employer-disclosed pay is used",
                   "Job-ad counts measure employer demand, not the size of the talent pool"]
    if n_relevant > s.max_postings:
        limitations.append(f"{n_relevant} relevant postings found; the {s.max_postings} most recent were analysed")
    if too_few:
        limitations.append(f"Only {n_relevant} relevant postings found (threshold {s.min_postings}); "
                           "findings are directional")

    notes = RunNotes(
        questions_and_answers=[QA(**x) for x in state.get("qa", [])],
        plan_review=state.get("plan_review", "not requested"),
        search_attempts=attempts,
        broadening_retries_used=max(0, state.get("fetch_attempt", 1) - 1),
        stopped_with_too_few_postings=too_few,
        postings_fetched_unique=len(state.get("postings", {})),
        postings_relevant=n_relevant,
        postings_analysed=len(posts),
        analysis_batches=len(state.get("batch_results", [])),
        assumptions=assumptions,
        data_limitations=limitations,
        errors=list(state.get("errors", [])),
        llm_events=list(state.get("llm_events", [])),
    )

    draft = None
    events: list[str] = []
    if posts:
        facts_txt = "\n".join(f"- {f.id} [{f.confidence}, n={f.n_postings}]: {f.statement}" for f in facts)
        search_notes = (f"{len(attempts)} search attempt(s), {notes.broadening_retries_used} broadening retries; "
                        + ("retry limit reached with too few postings" if too_few else "enough postings found"))
        try:
            draft = ctx.llm.structured(
                BriefDraft, prompts.BRIEF_SYSTEM,
                prompts.BRIEF_USER.format(role=state["role"], location=state["location"],
                                          country=state["country_code"], currency=report_ccy,
                                          search_notes=search_notes, assumptions="; ".join(assumptions) or "none",
                                          signals=json.dumps(outlook_signals(stats, s.min_postings), indent=1),
                                          observations="\n".join(f"- {o}" for o in observations) or "none",
                                          facts=facts_txt),
                label="write brief", events=events)
        except LLMError as exc:
            notes.errors.append(f"Brief-writing LLM failed; deterministic brief produced ({exc})")
    else:
        notes.errors.append("No relevant postings were found, so no market analysis was possible")
    notes.llm_events.extend(events)

    brief = assemble_brief(role=state["role"], location=state["location"], country_code=state["country_code"],
                           currency=report_ccy, stats=stats, facts=facts, draft=draft, run_notes=notes,
                           min_postings=s.min_postings)
    if not posts:
        brief.summary = (f"No relevant {state['role']} postings were found for {state['location'] or 'this market'} "
                         "after all search attempts, so no market figures can be given. "
                         "Check the role title or try a wider location.")

    # Long-term memory: remember preferences for the next run.
    save_preferences(runtime.store, ctx.user_id, {
        "currency": state.get("currency"), "country_code": state["country_code"],
        "last_role": state["role"], "last_location": state["location"]})
    if ctx.on_memory_saved:
        ctx.on_memory_saved()

    return {"brief": brief.model_dump(mode="json"), "brief_markdown": render_markdown(brief)}
