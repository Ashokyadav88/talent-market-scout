# Talent Market Scout Agent

**Live Demo:** [Launch Talent Market Scout](https://talent-market-scout-ashok.streamlit.app)

A human-in-the-loop AI agent, built with **LangGraph** and **LangChain**, that turns a hiring request
such as *"Data Analyst, Bangalore"* into an **evidence-backed talent market brief**. The brief covers
how many jobs are open, what they pay, which skills employers want, and how hard the role will be to
hire. Every number in the brief traces back to real job postings from the **Adzuna** jobs API.

- **Graph:** a typed LangGraph `StateGraph` with two routing decisions: *Request clear?* and *Enough postings?*
- **Human-in-the-loop:** the run pauses with `interrupt()` to ask 1-3 clarifying questions and resumes with
  `Command(resume=...)` on the same checkpointed thread. An optional second pause lets you approve or edit
  the search plan.
- **Tool calling:** Adzuna is exposed as a LangChain `@tool` bound to Gemini, and the model decides the calls.
- **Structured output:** every LLM step returns a Pydantic model, and the brief is a Pydantic `MarketBrief`
  (JSON plus Markdown).
- **Parallel analysis:** postings are split into batches and analysed in parallel with LangGraph's `Send` API.
- **Long-term memory:** a LangGraph `Store` remembers preferences such as currency across runs.
- **Dashboard:** a Streamlit app that handles both pauses and visualises the brief.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the graph diagram and [docs/WRITEUP.md](docs/WRITEUP.md)
for the one-page write-up.

## Quick start (Windows, PowerShell)

Requires Python 3.11+.

```powershell
git clone https://github.com/Ashokyadav88/talent-market-scout.git
cd talent-market-scout
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then add your keys to .env
python scripts/check_env.py   # verifies libraries and that keys are set (never prints them)
```

On macOS or Linux, use `source .venv/bin/activate` and `cp .env.example .env`.

### API keys (free-tier available)

| Key | Where to get it |
|---|---|
| `GOOGLE_API_KEY` | https://aistudio.google.com/apikey |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | https://developer.adzuna.com/signup |

Keys live only in `.env`, which is git-ignored. They are never logged, printed or written to briefs.

## Running

**Dashboard:**

```powershell
streamlit run app.py
```

Type a request, answer any clarifying questions, and read the brief in tabs: insights, recommendations,
charts, run notes, evidence, and downloads. Tick **Review plan** to pause before any API call and approve
or edit the search plan.

**Command line:**

```powershell
python -m talent_scout "Engineer, Texas"
python -m talent_scout "Data Analyst, Bangalore" --review-plan --save out/da_blr
```

**Tests (offline, no keys or quota needed):**

```powershell
python -m pytest -q
```

The 44 tests use a scripted fake LLM and a mock Adzuna server. They cover the graph routing, both pauses,
the 2-retry broadening limit, more than 200 postings batched in parallel, API errors, timeouts and rate
limits, LLM failures, salary normalisation, skill merging, the number-traceability guard, long-term
memory, the quota budget, and a headless test of the Streamlit UI.

## Adzuna quota protection

The free Adzuna tier has very few calls, so the client enforces:

| Guard | Default | Setting |
|---|---|---|
| Lifetime live-call budget, persisted in `.data/adzuna_usage.json`; every HTTP attempt counts, including retries and pages | 15 | `ADZUNA_CALL_BUDGET` |
| Live calls per run | 5 | `SCOUT_MAX_API_CALLS_PER_RUN` |
| Tool calls per fetch step | 3 | `SCOUT_MAX_API_CALLS_PER_FETCH` |
| Disk cache of responses; repeat queries are free | 30 days | `SCOUT_CACHE_TTL_HOURS` |
| Replay from cache only, with zero live calls | off | `ADZUNA_CACHE_ONLY=1` |

When a budget is spent, the agent makes no request. It records the reason in the brief's run notes and
continues with what it has.

## Output

Each run produces a `MarketBrief` ([talent_scout/models.py](talent_scout/models.py)) as JSON and Markdown:

- **Summary:** 2-3 sentences.
- **Insights:** each has a confidence tag (High, Medium or Low), the number of postings behind it, and
  the IDs of the facts it cites.
- **Recommendations:** job title, salary band (P25-P75 of disclosed annualised pay, when at least 3 salaries are disclosed), top skills for the
  job description, and tips.
- **Hiring outlook:** Favourable, Competitive or Hard to fill, with a one-line reason.
- **Run notes:** questions and answers, plan review, every search attempt with its tool calls, retries
  used, posting counts, assumptions, data limitations, handled errors and LLM retries.
- **Evidence:** every computed fact with its postings count and confidence.

**Confidence thresholds:**

| Tag | Rule |
|---|---|
| High | 30 or more postings with consistent evidence |
| Medium | 10-29 postings, or 30+ with mixed evidence (pay disclosed by fewer than 25% of postings, or a P25-P75 spread wider than the median) |
| Low | fewer than 10 postings; directional only |

An insight citing several facts takes the weakest confidence among them. At around 30 postings a single
unusual ad moves a share by about 3 points, which is acceptable for a client brief. Below 10 postings, one
ad moves it by 10 points or more.

Sample runs are in [samples/](samples/).

## Project layout

```
app.py                     Streamlit dashboard
talent_scout/
  graph.py                 StateGraph wiring: nodes, conditional edges, Send fan-out
  nodes.py                 node functions and routing functions
  state.py                 typed ScoutState plus run-time context
  models.py                Pydantic schemas (LLM outputs, postings, facts, MarketBrief)
  prompts.py               all prompts
  llm.py                   Gemini wrapper: structured output, retry with feedback, fallback model
  tools.py                 search_jobs LangChain @tool
  adzuna.py                Adzuna client: retries, backoff, cache, call budget
  analysis.py              dedupe, relevance, salary normalisation, skill merging, stats, confidence
  brief.py                 brief assembly, number-traceability guard, Markdown rendering
  memory.py                LangGraph Store for long-term preferences
  fx.py                    optional currency conversion (ECB rates, no key needed)
  runner.py / cli.py       session driver (thread_id, interrupts, resume) and CLI
tests/                     offline test suite
samples/                   two recorded live runs
docs/                      architecture, write-up, demo script, interview guide
```

## Known limitations

- Adzuna returns only a short description snippet (about 500 characters), so skill counts undercount
  skills that appear only in the full ad.
- Salary disclosure is low in some markets (India especially), so pay figures can rest on very few
  postings. The brief flags this, and no band is given below 3 disclosed salaries.
- Adzuna's estimated salaries are excluded on purpose. Only employer-disclosed pay is used.
- Hourly, monthly and annual pay is inferred from the LLM's reading plus magnitude rules. Unusual pay
  formats can still be misread.
- The hiring outlook is an LLM judgement grounded in demand and recency signals. It does not measure
  talent supply: job ads show employer demand, not how many candidates exist.
- Gemini's free tier is rate-limited (about 10 requests per minute). Runs are throttled, so a full run
  can take a few minutes.
- `MemorySaver` keeps paused runs in memory only. Restarting the app loses a paused run. Production would
  use `SqliteSaver` or `PostgresSaver`.
- Relevance filtering matches titles by keywords, which can drop unusual but relevant titles.
- Employer names are not normalised, so "Oracle" and "Oracle Corporation" are counted separately
  (visible in the Engineer/Texas sample).

## Deploying (optional)

The app runs on Streamlit Community Cloud. Push the repo to GitHub, create an app pointing at `app.py`,
and add `GOOGLE_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` under *Secrets*. Never commit
`.streamlit/secrets.toml`.

