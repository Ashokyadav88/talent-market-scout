# One-page write-up: Talent Market Scout Agent

## Architecture

The agent is a LangGraph `StateGraph` with nine nodes and four conditional edges. The full diagram is in
[ARCHITECTURE.md](ARCHITECTURE.md).

`intake → (clear?) → clarify ⏸ → intake …` · `plan → (review?) → review_plan ⏸ → fetch → (enough?) → broaden → fetch …`
· `prepare_analysis → Send × N → analyse_batch → write_brief`

**State.** `ScoutState` is a `TypedDict` of JSON-friendly fields grouped by stage: input, intake, the
clarification audit trail, the search, the analysis and the output. Fields that many nodes add to (`qa`,
`assumptions`, `search_attempts`, `batch_results`, `errors`) use an `operator.add` reducer. That reducer is
what lets parallel `Send` batches write results concurrently without overwriting each other.

**Why this shape.** Each decision the spec asks for is a separate routing function. The graph diagram
therefore reads like the business process, and each decision can be unit-tested on its own.

The main design choice is **a split of labour between the LLM and Python**:
- Gemini does what needs judgement: ambiguity detection, search planning, choosing tool calls, extracting
  skills and pay periods from messy ad text, and writing prose.
- Python computes every number: dedupe, relevance, annualised P25/median/P75, disclosure share, skill
  counts (canonicalised, counted once per posting) and confidence tags.

The brief-writing prompt receives these numbers as *facts with IDs*. The model must cite fact IDs, and a
guard checks every number it writes against the cited facts. An insight with an unknown fact is dropped.
An insight with an unverifiable number is rewritten from its facts. The rule "every number traces back to
real postings" is therefore enforced in code, not just requested in the prompt.

## Human-in-the-loop

**Pause 1: clarify.** It runs when intake judges the role or location ambiguous ("Engineer", "Texas").
The node calls `interrupt({...questions})`, the `MemorySaver` checkpointer stores the state under the run's
`thread_id`, and control returns to the UI or CLI. Submitting answers calls
`graph.stream(Command(resume=answers), {"thread_id": same})`. LangGraph reloads the checkpoint and
re-executes the `clarify` node, and this time `interrupt()` returns the answers. They are appended to `qa`,
and the graph loops back to `intake` to re-assess.

The node has no side effects before `interrupt()`, so re-execution is safe. If answers stay vague, after
two rounds the agent proceeds on explicit assumptions recorded in the run notes, instead of asking forever.

**Pause 2: plan review (optional).** It runs after planning and before any jobs-API call. You can approve
the plan, or edit the titles, location or date window. Invalid edits are rejected and the original plan is
kept.

## Failure modes (honest)

- **Thin data in some markets.** Adzuna returns about a 500-character snippet per ad, so skills are
  under-counted. Indian postings rarely disclose pay: in the Bangalore sample only a handful did. The
  agent says so and refuses to give a salary band below 3 disclosed salaries, but the brief is then weak
  on pay.
- **Relevance filter.** Title keyword matching drops unusual but relevant titles and can keep
  near-misses. Adzuna's full-text search pulls in many irrelevant ads (for "Data Analyst Bangalore",
  most of the fetched postings were not data-analyst titles).
- **Outlook is a judgement.** Job ads measure employer demand, not candidate supply. Favourable,
  Competitive or Hard to fill is an LLM call grounded in demand and recency signals, not a measured
  supply/demand ratio.
- **Pay period inference** (hourly vs monthly vs annual) relies on the LLM's reading plus magnitude rules
  and can misclassify unusual formats.
- **Quotas.** The Gemini free tier is about 10 requests per minute, and the Adzuna trial is about 25
  calls. Runs are throttled, the Adzuna client enforces a persistent call budget, and every response is
  cached. A live demo can still hit rate limits; the agent degrades rather than crashes.
- **Paused runs are in memory.** A paused run is lost if the app restarts (`MemorySaver`).

## What's next

1. Fetch full job descriptions (where publisher terms allow) for better skill recall.
2. Use a persistent checkpointer (`PostgresSaver`) and store so paused runs survive restarts.
3. Add a supply signal (for example, candidate-profile counts) so the outlook measures demand vs supply.
4. Track postings over time to measure trend, not just a snapshot.
5. Build an evaluation set of hand-labelled postings to measure skill-extraction precision and recall
   and pay-period accuracy, and to tune the prompts against it.
6. Add a second jobs source to reduce single-aggregator bias.
