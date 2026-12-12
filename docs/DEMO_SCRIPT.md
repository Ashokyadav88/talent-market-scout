# Demo walkthrough script (2-3 minutes)

Record with the Windows Game Bar (Win + Alt + R) or Loom. Have the dashboard open (`streamlit run app.py`),
VS Code on `talent_scout/graph.py`, and `docs/ARCHITECTURE.md` rendered.

**Save Adzuna quota:** record the demo against requests that are already cached (the two sample
requests), or set `ADZUNA_CACHE_ONLY=1` in `.env`. A cached replay still runs the full graph, including
the pauses, Gemini tool calling and analysis.

| Time | Show | Say |
|---|---|---|
| 0:00-0:15 | README top | "This agent turns a hiring request into an evidence-backed market brief. It's a LangGraph graph with Gemini and live Adzuna postings." |
| 0:15-0:50 | `graph.py` + architecture diagram | "Nine nodes. Two routing decisions the spec asks for, `route_after_intake` and `route_after_fetch`, are conditional edges, so the decisions live in the graph. Broadening loops back to fetch at most twice. Analysis fans out with `Send`, one parallel task per 50 postings." |
| 0:50-1:10 | `state.py` | "Typed state grouped by stage. Fields like `qa` and `batch_results` use an append reducer, which is what makes parallel batches safe." |
| 1:10-1:45 | Dashboard: type "Engineer, Texas" | "It's ambiguous, so the graph hits `interrupt()` and the checkpointer saves the state on this thread. I answer, and the UI sends `Command(resume=answers)` on the same thread_id. The `clarify` node re-runs, `interrupt` returns my answers, and intake re-assesses." |
| 1:45-2:20 | Brief tabs: Insights → Evidence → Run notes | "Gemini wrote the words, but every number was computed in Python and passed in as facts with IDs. A guard rejects any number not in the cited facts. Confidence tags come from explicit thresholds. Run notes show the questions, every tool call and any retries." |
| 2:20-2:45 | `llm.py`, `adzuna.py` | "Robustness: structured output with retry-with-feedback and a fallback model, deterministic fallbacks in every node, and Adzuna retries, cache and a hard call budget. Forty offline tests cover the edge cases." |
| 2:45-3:00 | WRITEUP failure modes | "Honest limits: snippets under-count skills, Indian ads rarely disclose pay, and the outlook measures demand, not supply. Next I'd add full descriptions and a persistent checkpointer." |
