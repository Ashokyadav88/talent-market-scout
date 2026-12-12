# Talent Market Scout Agent — Requirements Checklist

Traceability matrix for the assessment: where each requirement is implemented and how it is verified.
`[x]` done and verified · `[~]` partly done · `[ ]` needs you.

## A. Agent behaviour (spec steps 1–6)

| # | Requirement | Status | Implemented in | Verified by |
|---|---|---|---|---|
| A1 | Intake into typed state | [x] | `nodes.intake`, `state.ScoutState` | all graph tests |
| A2 | Decision "Request clear?" | [x] | `route_after_intake` (conditional edge) | `test_clear_request_goes_straight_through`, sample 2 |
| A3 | Pause with 1–3 questions, resume at the same point | [x] | `nodes.clarify` → `interrupt()` | `test_ambiguous_request_pauses_and_resumes_on_same_thread` |
| A4 | Skip the pause when the request is clear | [x] | `route_after_intake` | sample 1 |
| A5 | Vague answer: no infinite loop | [x] | `SCOUT_MAX_CLARIFY_ROUNDS` | `test_vague_answers_do_not_loop_forever` |
| A6 | Search plan (titles, location, dates, target) | [x] | `nodes.plan`, `SearchPlan` | samples |
| A7 | Fetch via tool calling (model decides) | [x] | `nodes.fetch`, `tools.search_jobs` | samples (tool-call log in run notes) |
| A8 | Dedupe | [x] | `analysis.dedupe` (id + fingerprint) | `test_dedupe_by_id_and_fingerprint` |
| A9 | Broaden, at most 2 retries | [x] | `route_after_fetch`, `nodes.broaden` | `test_too_few_postings_broadens_at_most_twice_then_continues`, sample 1 |
| A10 | Continue and say so in the brief | [x] | run notes `stopped_with_too_few_postings` | same test |
| A11 | Demand: count, recency, top employers | [x] | `analysis.compute_stats` | samples |
| A12 | Pay: median, P25–P75, disclosure share, one currency and period | [x] | `compute_stats`, `annualise` | `test_stats_exclude_predicted…`, `test_mixed_hourly_and_annual…` |
| A13 | Skills counted once per posting, variants merged | [x] | `canonical_skill` | `test_skills_merged_and_counted_once_per_posting` |
| A14 | More than 200 postings: batch and merge | [x] | `fan_out_batches` (`Send`) | `test_more_than_200_postings_are_batched_in_parallel` |
| A15 | Brief as JSON and Markdown | [x] | `MarketBrief`, `render_markdown` | `samples/*/brief.json`, `brief.md` |
| A16–A21 | Summary, insights (confidence + n), recommendations, outlook, run notes, thresholds | [x] | `brief.assemble_brief`, `analysis.CONFIDENCE_RULES` | samples, `test_brief_guards…` |

## B. Edge cases

| # | Edge case | Status | Verified by |
|---|---|---|---|
| B1 | More than 200 postings | [x] | batching test (260 postings, 6 parallel batches) |
| B2 | Niche role, few postings | [x] | broaden test; no salary band invented |
| B3 | Vague request or vague answer | [x] | sample 2, vague-answer test |
| B4 | Hourly vs annual pay, missing pay | [x] | unit tests; Adzuna estimates excluded |
| B5 | API rate limits, timeouts, errors | [x] | client tests (429, 503, 401, timeout, malformed record), `test_api_errors_do_not_crash` |

## C. MUST HAVE

| # | Requirement | Status | Where |
|---|---|---|---|
| C1 | `StateGraph` + typed state | [x] | `graph.py`, `state.py` |
| C2 | `interrupt()` + `Command(resume=...)` | [x] | `nodes.clarify`, `runner.resume` |
| C3 | Checkpointer (`MemorySaver`) | [x] | `graph.build_graph` |
| C4 | Conditional edges for both decisions | [x] | `graph.py`; `test_graph_structure…` |
| C5 | `@tool` bound to the model | [x] | `tools.py`, `llm.with_tools` (`bind_tools`) |
| C6 | Pydantic structured output | [x] | `llm.structured` (`with_structured_output`) |

## D. RECOMMENDED

| # | Requirement | Status | Where |
|---|---|---|---|
| D1 | Web UI handling the pause | [x] | `app.py`; `tests/test_app.py` |
| D2 | Deployed app link | [ ] | needs your GitHub and Streamlit Cloud account (README → Deploying) |
| D3 | Second pause: plan review and edit | [x] | `nodes.review_plan`; `test_plan_review_pause_approve_and_edit` |
| D4 | Parallel batches with `Send` | [x] | `fan_out_batches` |
| D5 | Retry or fallback model on malformed output | [x] | `llm.py`; `tests/test_llm.py` |

## E. BONUS

| # | Requirement | Status | Where |
|---|---|---|---|
| E1 | Long-term memory `Store` | [x] | `memory.py`; `test_long_term_memory…` |

## F. Deliverables

| # | Deliverable | Status | Location |
|---|---|---|---|
| F1 | Clean code, meaningful commits | [x] | git history |
| F2 | README | [x] | `README.md` |
| F3 | `.env.example`, no secrets | [x] | `.gitignore`; `scripts/secret_scan.py` |
| F4 | Public GitHub repo | [ ] | you create and push (commands in the final message) |
| F5 | Clear sample run | [x] | `samples/01_clear_data_analyst_bangalore/` |
| F6 | Ambiguous sample run | [x] | `samples/02_ambiguous_engineer_texas/` |
| F7 | One-page write-up | [x] | `docs/WRITEUP.md` |
| F8 | Demo video (2–3 min) | [ ] | you record; script in `docs/DEMO_SCRIPT.md` |
| F9 | Interview guide | [x] | `docs/INTERVIEW_GUIDE.md` |

## G. Rules

| Rule | Compliance |
|---|---|
| No off-the-shelf salary product | raw Adzuna search results only; all analysis is our own |
| Assessment PDF not committed | never copied into the repo; `*.pdf` git-ignored; secret scan rejects PDFs |
| Keys only in `.env` | `.env` git-ignored; keys never logged; secret scan passes |
| No forbidden scraping | official Adzuna REST API only |
| Adzuna trial quota | persistent 15-call budget, per-run cap, 30-day cache, cache-only mode |
