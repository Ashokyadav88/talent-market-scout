# Architecture

## Graph

```mermaid
flowchart TD
    START((START)) --> intake
    intake{{"intake<br/>LLM: extract + Request clear?"}} -- "is_clear = false" --> clarify
    clarify["clarify<br/>⏸ interrupt() #1<br/>1-3 questions"] -- "Command(resume=answers)" --> intake
    intake -- "is_clear = true" --> plan
    plan["plan<br/>LLM -> SearchPlan"] -- "review_plan = true" --> review_plan
    plan -- "review_plan = false" --> fetch
    review_plan["review_plan<br/>⏸ interrupt() #2<br/>approve / edit"] --> fetch
    fetch{{"fetch<br/>Gemini + bound @tool search_jobs<br/>dedupe + relevance filter"}} -- "too few AND retries < 2" --> broaden
    broaden["broaden<br/>LLM -> wider plan"] --> fetch
    fetch -- "enough OR retries used up OR API down" --> prepare_analysis
    prepare_analysis -- "Send() x N batches" --> analyse_batch
    prepare_analysis -- "0 postings" --> write_brief
    analyse_batch["analyse_batch (parallel)<br/>LLM -> BatchAnalysis"] --> write_brief
    write_brief["write_brief<br/>Python stats -> Facts<br/>LLM -> BriefDraft<br/>assemble MarketBrief"] --> END((END))
```

Defined in [`talent_scout/graph.py`](../talent_scout/graph.py); nodes and routing functions in
[`talent_scout/nodes.py`](../talent_scout/nodes.py).

| Edge | Type | Function | Decision |
|---|---|---|---|
| intake → clarify / plan | conditional | `route_after_intake` | **Request clear?** |
| clarify → intake | normal | – | re-assess with answers added to state |
| plan → review_plan / fetch | conditional | `route_after_plan` | user asked to review the plan? |
| fetch → broaden / prepare_analysis | conditional | `route_after_fetch` | **Enough postings?** (≥ 30 relevant; max 2 retries; skip if the API itself is down) |
| broaden → fetch | normal | – | fetch again |
| prepare_analysis → analyse_batch × N | conditional, `Send` | `fan_out_batches` | one parallel task per 50 postings |
| analyse_batch → write_brief | normal (fan-in) | – | waits for all batches |

## State (`ScoutState`, `talent_scout/state.py`)

| Group | Field | Purpose |
|---|---|---|
| Input | `request`, `review_plan` | raw text; whether to pause on the plan |
| Intake | `role`, `location`, `country_code`, `currency`, `seniority`, `work_mode` | normalised request; `country_code` selects the Adzuna endpoint and so the local currency |
| Memory | `preferences` | loaded from the LangGraph `Store` at intake |
| HITL | `is_clear`, `pending_questions`, `clarify_round` | drives decision 1; `clarify_round` caps the loop |
| HITL | `qa` (append), `assumptions` (append) | audit trail that flows into run notes |
| Search | `plan`, `plan_review`, `fetch_attempt` | current `SearchPlan`; `fetch_attempt - 1` = retries used |
| Search | `postings`, `relevant_ids`, `reported_total`, `search_attempts` (append), `last_fetch_had_success` | deduped postings (by id), relevance-filtered ids, per-attempt tool-call log |
| Analysis | `n_batches`, `batch_results` (append) | `operator.add` reducer lets parallel batches write concurrently |
| Output | `brief`, `brief_markdown` | `MarketBrief` JSON and its Markdown rendering |
| Diagnostics | `errors`, `llm_events` (append) | handled failures and LLM retries, surfaced in run notes |

State holds only JSON-friendly data so each checkpoint serialises cleanly. Pydantic models
validate it at node boundaries.

## Division of labour: LLM vs Python

| Gemini does (judgement and language) | Python does (anything numeric) |
|---|---|
| decide whether a request is ambiguous; write questions | dedupe (id + title/company/location fingerprint) |
| plan title variants and broader locations | relevance filter on titles |
| choose `search_jobs` calls (tool calling) | salary annualisation, P25/median/P75, disclosure share |
| broaden the plan | skill canonicalisation and once-per-posting counting |
| extract skills, salary period, seniority, work mode per posting | confidence tags from thresholds |
| write the summary, insights, title, outlook, tips | verify every number in the LLM's text against the cited facts |

This split is the main design decision. It is how "every number traces back to real
postings" is guaranteed rather than hoped for.

## Reliability layers

1. **Structured output.** Every LLM call uses `with_structured_output(PydanticModel)`.
2. **Retry with feedback, then fallback model.** Attempt 1 is the primary model; attempt 2
   resends with the validation error appended; attempt 3 switches to `gemini-3.5-flash-lite`.
3. **Deterministic fallback per node.** Intake falls back to asking the user. Plan uses the
   role as the title. Fetch calls the tool directly. Broaden walks a location ladder.
   Analysis falls back to a keyword skill scan. Brief writing falls back to a rule-based brief.
4. **Traceability guard.** An insight citing an unknown fact is dropped. An insight with a
   number not found in its cited facts is rewritten from those facts.
5. **Adzuna client.** Timeouts; retries with backoff on 429/5xx (honouring `Retry-After`);
   no retry on 401/403; a 24 h disk cache; a per-step call budget.

## Human-in-the-loop mechanics

`clarify` calls `interrupt(payload)`. LangGraph saves the state to the `MemorySaver`
checkpointer under the run's `thread_id` and returns control to the caller, which shows the
questions. The caller then invokes `graph.stream(Command(resume=answers), {"thread_id": same})`.
LangGraph reloads the checkpoint and re-executes `clarify` from the top, and this time
`interrupt()` returns `answers`. The node appends them to `qa` and routes back to `intake`,
which re-assesses using the answers. If answers stay vague, after `SCOUT_MAX_CLARIFY_ROUNDS`
(2) the agent proceeds on stated assumptions instead of looping.

Nothing before `interrupt()` has side effects, so the re-execution on resume is safe.
