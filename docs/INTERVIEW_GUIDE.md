# Interview preparation guide

This guide is written for someone new to LangGraph. Read it top to bottom once, then practise the Q&A
out loud.

## 1. Concepts in plain English

| Term | Plain meaning | Where in this project |
|---|---|---|
| **LangChain** | A library that gives one interface to many LLMs, plus building blocks: messages, tools, structured output. | `llm.py`, `tools.py` |
| **LangGraph** | A library for building agents as a *graph*: boxes (nodes) joined by arrows (edges), with shared memory (state). | `graph.py` |
| **StateGraph** | The graph object. You give it a state schema, add nodes and edges, then `compile()` it. | `build_graph()` |
| **State** | A dictionary every node can read. A node returns a *partial update*, and LangGraph merges it in. | `state.py` |
| **Reducer** | Rule for merging an update into a field. Default is overwrite; `operator.add` means append. | `Annotated[list, operator.add]` |
| **Node** | A plain Python function `(state) -> update`. | `nodes.py` |
| **Edge** | "After node A, go to node B." | `g.add_edge` |
| **Conditional edge** | "After node A, call this function to decide where to go next." | `route_after_intake`, `route_after_fetch` |
| **Checkpointer** | Saves the state after every step, keyed by `thread_id`. This makes pause/resume possible. | `MemorySaver()` |
| **thread_id** | The ID of one conversation/run. Resume must use the same one. | `runner.py` |
| **interrupt()** | Called inside a node, it pauses the whole graph and hands a payload to the caller. | `clarify`, `review_plan` |
| **Command(resume=…)** | How the caller continues a paused graph; the value becomes `interrupt()`'s return value. | `runner.resume()` |
| **Send** | Lets a conditional edge launch *many copies* of a node in parallel, each with its own input. | `fan_out_batches` |
| **Store** | Long-term memory shared *across* threads/runs (unlike the checkpointer, which is per thread). | `memory.py` |
| **@tool** | Decorator turning a Python function into a tool an LLM can call; the docstring and type hints become its schema. | `tools.py` |
| **bind_tools** | Gives the LLM the tool schemas; the model can then reply with `tool_calls` instead of text. | `llm.with_tools` |
| **with_structured_output** | Forces the LLM to return data matching a Pydantic model, validated automatically. | `llm.structured` |
| **Pydantic** | Python data classes with validation. If the data doesn't match, it raises an error. | `models.py` |

## 2. Walk through one run (memorise this story)

1. The user types **"Engineer, Texas"**.
2. **intake**: Gemini returns a `RequestAssessment` with `is_clear=False` and two questions. Code guards
   also check the country code and that a role and location exist.
3. **route_after_intake** returns `"clarify"`.
4. **clarify** calls `interrupt({...questions})`. The graph stops and the checkpointer has saved the state.
   The UI shows the questions.
5. The user answers. The UI calls `session.resume(answers)`, which runs
   `graph.stream(Command(resume=answers), config_with_same_thread_id)`.
6. LangGraph reloads the checkpoint and **re-runs `clarify` from the start**. This time `interrupt()`
   *returns* the answers. The node appends them to `qa`, and the edge goes back to **intake**.
7. intake re-assesses with the answers: now clear (Software Engineer, Austin, US). It routes to **plan**.
8. **plan**: Gemini returns a `SearchPlan` (title variants, location, days, target, broader locations).
9. **fetch**: Gemini is bound to `search_jobs` and decides the calls. We run them, then dedupe (by ID
   and by title+company+location) and filter for relevance by title.
10. **route_after_fetch**: if there are 30 or more relevant postings, go to analysis. Otherwise, if
    retries remain, go to **broaden**, which widens location or dates and goes back to fetch. After 2
    retries we continue anyway and the brief says so.
11. **prepare_analysis**, then **fan_out_batches** returns `[Send("analyse_batch", batch1), ...]`. The
    batches run in parallel, and each one extracts skills, pay period, seniority and work mode.
12. **write_brief**: Python merges the batches, computes the stats and facts, and calls Gemini once for
    a `BriefDraft`. The traceability guard checks it, and the result is assembled into a `MarketBrief`
    and rendered to Markdown. Preferences are saved to the Store.

## 3. Likely questions and good answers

**Why LangGraph rather than a simple chain or loop?**
The task has loops (clarify, then intake; broaden, then fetch), pauses that must survive across HTTP
requests, and parallel fan-out. LangGraph gives all three, with explicit, inspectable routing and
checkpointing for free.

**Walk me through your state, field by field.**
Use the table in ARCHITECTURE.md. Key points: JSON-only values so checkpoints serialise; append reducers
for audit trails and parallel results; `fetch_attempt - 1` equals retries used; `country_code` fixes
the currency.

**How does resume know where to continue?**
The checkpointer stored the state *and* the pending node under the thread_id. `Command(resume=x)` on
that thread re-executes the interrupted node, and `interrupt()` returns `x`. That's why the code before
`interrupt()` must be side-effect-free.

**What if the user gives a vague answer?**
Intake runs again with the answers. If it is still unclear after 2 rounds (`SCOUT_MAX_CLARIFY_ROUNDS`),
the agent picks the broadest reasonable interpretation and records it as an assumption. It never loops
forever. There is a test for this: `test_vague_answers_do_not_loop_forever`.

**How does the model "decide" the tool calls?**
`bind_tools` gives Gemini the `search_jobs` schema. Gemini replies with `tool_calls` (name and args). We
execute them, send back `ToolMessage`s with short summaries, and Gemini can request more pages or stop.
Guards cap the calls and force the plan's country. If the model makes no calls, we call the tool
directly per title variant.

**Why not let the LLM compute salaries and counts?**
LLMs are unreliable at arithmetic and counting over many items, and the rubric demands traceability. So
the LLM extracts per-posting attributes, Python counts, and a guard verifies that any number in the
LLM's text appears in the cited facts.

**How do you handle more than 200 postings?**
Postings are split into batches of 50 (well below the threshold, for reliability), sent in parallel with
`Send`, and the `operator.add` reducer collects the results. `write_brief` merges them. Analysis is capped
at 500 postings (most recent first), and the cap is noted in the run notes.

**How do you handle hourly vs annual pay?**
The LLM reads each posting's pay period. If it is unknown, magnitude rules per currency apply (for
example, under USD 200 is treated as hourly). Values are annualised (×2080 for hourly, ×12 for monthly)
and implausible values are dropped. Adzuna's *estimated* salaries are excluded. All of this is listed in
the normalisation notes.

**How did you choose the confidence thresholds?**
High needs 30 or more postings, the point where one odd ad moves a share by only about 3 points. Medium
is 10-29 postings, or mixed evidence (low pay disclosure, or a very wide spread). Low is under 10 and is
directional only. Multi-fact insights take the weakest confidence.

**What happens when Adzuna fails or rate-limits?**
Timeouts and retries with backoff apply on 429/5xx, honouring `Retry-After`. There is no retry on
401/403. Errors come back as data, not exceptions, and go into run notes. If every call fails, the
router skips broadening (it cannot help) and the brief explains that no data was available. A
persistent call budget protects the tiny trial quota.

**What if Gemini returns malformed output?**
The flow is: attempt 1; attempt 2 with the validation error fed back; attempt 3 on a fallback model.
After that, each node has a deterministic fallback, so the run never crashes.

**What's the difference between the checkpointer and the Store?**
The checkpointer is short-term, per-thread memory that enables pause/resume. The Store is long-term,
cross-thread memory; here it holds currency and country preferences across runs.

**What would you improve?**
See "What's next" in WRITEUP.md: full descriptions, a persistent checkpointer, a supply signal, an
evaluation set, and trend tracking.

**What are the weaknesses?**
Be candid: snippet-only text, low pay disclosure in India, title-keyword relevance, and an outlook that
is a judgement about demand rather than supply.

## 4. Live-interview checklist

The interviewers will give you a role and location on the spot.

- [ ] Run `python scripts/check_env.py` beforehand.
- [ ] Check remaining Adzuna quota in the dashboard sidebar ("Adzuna live calls used"). A new
      role/location costs about 1-5 live calls.
- [ ] Have `streamlit run app.py` already running.
- [ ] If their request is clear, point out that the pause was skipped, and why.
- [ ] If they give an ambiguous request, show the pause, the thread_id staying the same, and the Q&A in
      run notes.
- [ ] Open the **Evidence** tab to prove numbers trace back to postings.
- [ ] If something fails, open **Run notes → Errors handled** and explain the fallback. Failing
      gracefully is part of the rubric.

## 5. Commands cheat-sheet

```powershell
streamlit run app.py
python -m talent_scout "Nurse, Manchester"
python -m talent_scout "Engineer, Texas" --review-plan
python -m pytest -q
python scripts/check_env.py
```
