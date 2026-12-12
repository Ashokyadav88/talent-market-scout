"""Streamlit dashboard for the Talent Market Scout Agent.

Run:  streamlit run app.py

How the human-in-the-loop pause works in the UI:
  * The `ScoutSession` (compiled graph + MemorySaver checkpointer + thread_id) is kept
    in `st.session_state`, so it survives Streamlit's script re-runs.
  * When the graph hits `interrupt()`, `session.start()` returns a Step of kind
    "clarify" / "plan_review"; we render a form.
  * Submitting the form calls `session.resume(answers)` -> `Command(resume=answers)`
    on the SAME thread_id, so the graph continues from the paused node.
"""
from __future__ import annotations

import json
import os

import streamlit as st

st.set_page_config(page_title="Talent Market Scout", page_icon="🔭", layout="wide")

# On Streamlit Community Cloud, secrets come from st.secrets; mirror them into env vars
# before importing the package (config reads os.environ). Locally, .env is used.
try:
    for _k in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # noqa: BLE001 - no secrets file locally is fine
    pass

from talent_scout.analysis import fmt_money  # noqa: E402
from talent_scout.config import get_settings  # noqa: E402
from talent_scout.memory import clear_preferences, load_preferences, persist_store  # noqa: E402
from talent_scout.models import MarketBrief  # noqa: E402
from talent_scout.runner import ScoutSession  # noqa: E402

OUTLOOK_COLORS = {"Favourable": "#1a7f37", "Competitive": "#b35900", "Hard to fill": "#c62828"}
CONF_COLORS = {"High": "#1a7f37", "Medium": "#b35900", "Low": "#6b7280"}

st.markdown("""
<style>
.badge {display:inline-block;padding:2px 10px;border-radius:12px;font-size:0.8rem;font-weight:600;color:white}
.outlook {padding:14px 18px;border-radius:10px;border-left:6px solid;background:rgba(127,127,127,0.06);margin-bottom:8px}
.small {color:#6b7280;font-size:0.85rem}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
def get_session() -> ScoutSession | None:
    if "scout" not in st.session_state:
        try:
            st.session_state.scout = ScoutSession.create(user_id=st.session_state.get("user_id", "default"))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not start the agent: {exc}")
            return None
    return st.session_state.scout


def run_step(fn, *args):
    status = st.status("Agent running...", expanded=True)
    session = st.session_state.scout
    session.context.progress = lambda msg: status.write(f"• {msg}")
    try:
        step = fn(*args)
        st.session_state.step = step
        status.update(label="Paused - waiting for you" if step.kind != "done" else "Brief ready",
                      state="complete", expanded=False)
    except Exception as exc:  # noqa: BLE001
        status.update(label="Run failed", state="error")
        st.session_state.step = None
        st.error(f"The run failed unexpectedly: {type(exc).__name__}: {exc}")
    st.rerun()


def badge(text: str, color: str) -> str:
    return f'<span class="badge" style="background:{color}">{text}</span>'


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
s = get_settings()
with st.sidebar:
    st.header("🔭 Talent Market Scout")
    st.caption("LangGraph agent · Gemini · Adzuna live postings")
    keys_ok = all([s.google_api_key, s.adzuna_app_id, s.adzuna_app_key])
    st.write("API keys:", "✅ configured" if keys_ok else "❌ missing - add them to `.env`")
    session = get_session() if keys_ok else None
    if session:
        b_ = session.context.client.budget
        st.metric("Adzuna live calls used", f"{b_.used()} / {b_.limit}",
                  help="Persistent budget across runs. Cached queries cost nothing. Set ADZUNA_CACHE_ONLY=1 "
                       "to replay cached results only.")
        st.subheader("Long-term memory")
        prefs = load_preferences(session.store, session.context.user_id)
        if prefs:
            st.json(prefs, expanded=False)
            if st.button("Forget my preferences"):
                clear_preferences(session.store, session.context.user_id)
                persist_store(session.store, s.memory_file)
                st.rerun()
        else:
            st.caption("Nothing remembered yet. Preferences such as currency are saved after a run.")
        st.subheader("Thread")
        st.code(session.thread_id[:8], language=None)
        st.caption("Each run has its own checkpointed thread; a pause resumes on the same thread.")
    with st.expander("How it works"):
        st.markdown("""
1. **Intake** - the LLM extracts role, location, country and decides if the request is clear.
2. **Clarify** - if not, the graph *pauses* (`interrupt()`) and asks you 1-3 questions.
3. **Plan** - title variants, location, date range, target count (optionally reviewed by you).
4. **Fetch** - Gemini calls the `search_jobs` tool; results are deduplicated.
5. **Enough postings?** - if not, broaden and refetch (max 2 retries).
6. **Analyse** - postings are split into batches analysed in parallel (`Send`).
7. **Brief** - numbers computed in Python, wording by Gemini via Pydantic structured output.
""")

# --------------------------------------------------------------------------- #
# Main: request form
# --------------------------------------------------------------------------- #
st.title("Talent Market Scout")
st.markdown("Turn a hiring request into an **evidence-backed talent market brief**: demand, pay, skills and "
            "how hard the role will be to fill - from live job postings.")

if not keys_ok:
    st.warning("Add `GOOGLE_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` to a `.env` file (see `.env.example`) "
               "and restart the app.")
    st.stop()

step = st.session_state.get("step")
paused = step is not None and step.kind != "done"

with st.form("request_form"):
    c1, c2 = st.columns([4, 1])
    request = c1.text_input("Hiring request", placeholder='e.g. "Data Analyst, Bangalore" or "Engineer, Texas"',
                            disabled=paused)
    c2.write("")
    review = c2.checkbox("Review plan", help="Pause so you can approve or edit the search plan before fetching.",
                         disabled=paused)
    submitted = st.form_submit_button("Run agent", type="primary", disabled=paused)
if submitted:
    if not request.strip():
        st.warning("Please enter a role and a location.")
    else:
        st.session_state.request = request.strip()
        run_step(session.start, request.strip(), review)

# --------------------------------------------------------------------------- #
# Pause 1: clarifying questions
# --------------------------------------------------------------------------- #
if step is not None and step.kind == "clarify":
    st.info(f"**The agent needs a little more detail** about “{step.payload.get('request')}” "
            f"(round {step.payload.get('round', 1)}). The run is paused on thread `{session.thread_id[:8]}`.")
    with st.form("clarify_form"):
        answers = {}
        for i, q in enumerate(step.payload["questions"]):
            answers[str(i)] = st.text_input(q, key=f"q_{session.thread_id}_{step.payload.get('round')}_{i}")
        go = st.form_submit_button("Submit answers & resume", type="primary")
    if go:
        run_step(session.resume, answers)
    if st.button("Cancel run"):
        st.session_state.step = None
        st.rerun()

# --------------------------------------------------------------------------- #
# Pause 2: plan review
# --------------------------------------------------------------------------- #
if step is not None and step.kind == "plan_review":
    plan = step.payload["plan"]
    st.info("**Review the search plan.** Nothing has been fetched yet. Approve it, or edit and resume.")
    with st.form("plan_form"):
        c1, c2 = st.columns(2)
        titles = c1.text_area("Title variants (one per line)", "\n".join(plan["title_variants"]))
        location = c2.text_input("Location ('where'; empty = whole country)", plan["location"])
        days = c2.number_input("Max days old", 1, 365, int(plan["max_days_old"]))
        target = c2.number_input("Target postings", 10, 500, int(plan["target_postings"]))
        st.caption(f"Country: `{plan['country_code']}` · Fallback locations: {plan['broader_locations']} · "
                   f"{plan.get('rationale', '')}")
        a, b = st.columns(2)
        approve = a.form_submit_button("Approve plan", type="primary")
        edit = b.form_submit_button("Use my edits")
    if approve:
        run_step(session.resume, {"action": "approve"})
    if edit:
        run_step(session.resume, {"action": "edit", "plan": {
            "title_variants": [t.strip() for t in titles.splitlines() if t.strip()],
            "location": location.strip(), "max_days_old": int(days), "target_postings": int(target)}})

# --------------------------------------------------------------------------- #
# Brief
# --------------------------------------------------------------------------- #
if step is not None and step.kind == "done" and step.brief:
    b = MarketBrief.model_validate(step.brief)
    stats = b.market_stats
    cur = b.currency
    rn = b.run_notes
    oc = OUTLOOK_COLORS[b.hiring_outlook.rating]

    st.divider()
    st.subheader(f"{b.role} · {b.location or b.country_code.upper()}")
    st.markdown(f'<div class="outlook" style="border-color:{oc}"><b>Hiring outlook:</b> '
                f'{badge(b.hiring_outlook.rating, oc)}<br>{b.hiring_outlook.reason}</div>', unsafe_allow_html=True)
    if rn.stopped_with_too_few_postings:
        st.warning(f"Only {rn.postings_relevant} relevant postings found after {rn.broadening_retries_used} "
                   "broadening retries. Findings are directional.")

    m = st.columns(4)
    m[0].metric("Postings analysed", rn.postings_analysed,
                help=f"{rn.postings_fetched_unique} unique fetched, {rn.postings_relevant} relevant")
    m[1].metric("Adzuna total ads", f"{stats.reported_total:,}" if stats.reported_total else "n/a")
    sal = stats.salary
    m[2].metric(f"Median pay ({cur}/yr)", fmt_money(sal.median, cur) if sal and sal.median else "n/a",
                help=f"P25-P75: {fmt_money(sal.p25, cur)} - {fmt_money(sal.p75, cur)}" if sal and sal.median else None)
    m[3].metric("Pay disclosed", f"{sal.disclosure_share:.0%}" if sal else "n/a")

    st.markdown("#### Summary")
    st.write(b.summary)

    tabs = st.tabs(["Insights", "Recommendations", "Charts", "Run notes", "Evidence", "Download"])
    with tabs[0]:
        for ins in b.insights:
            st.markdown(f"{badge(ins.confidence, CONF_COLORS[ins.confidence])} "
                        f"<span class='small'>{ins.dimension} · {ins.n_postings} postings · "
                        f"{', '.join(ins.fact_ids)}</span><br>{ins.text}", unsafe_allow_html=True)
            st.write("")
        st.caption(rn.confidence_rules)
    with tabs[1]:
        r = b.recommendations
        st.markdown(f"**Suggested job title:** {r.job_title}")
        if r.salary_band.low is not None:
            st.markdown(f"**Salary band:** {fmt_money(r.salary_band.low, cur)} - {fmt_money(r.salary_band.high, cur)} "
                        f"per year  \n<span class='small'>{r.salary_band.basis}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**Salary band:** not available - {r.salary_band.basis}")
        st.markdown("**Lead the JD with:** " + (", ".join(f"`{x}`" for x in r.top_skills) or "n/a"))
        for t in r.jd_tips:
            st.markdown(f"- {t}")
    with tabs[2]:
        c1, c2 = st.columns(2)
        if stats.top_skills:
            c1.markdown("**Most requested skills** (postings mentioning)")
            c1.bar_chart({k: v for k, v in stats.top_skills[:12]}, horizontal=True, color="#4f46e5")
        if stats.top_employers:
            c2.markdown("**Top hiring employers** (postings)")
            c2.bar_chart({k: v for k, v in stats.top_employers[:10]}, horizontal=True, color="#0e7490")
        if stats.salary_values:
            st.markdown(f"**Disclosed salaries** (annualised, {cur}, n={len(stats.salary_values)})")
            import collections
            vals = stats.salary_values
            lo, hi = min(vals), max(vals)
            width = max((hi - lo) / 10, 1)
            bins = collections.Counter(int((v - lo) // width) if v < hi else 9 for v in vals)
            st.bar_chart({fmt_money(lo + i * width, cur): bins.get(i, 0) for i in range(10)}, color="#4f46e5")
        c3, c4 = st.columns(2)
        if stats.work_mode_counts:
            c3.markdown("**Work arrangement**")
            c3.bar_chart(stats.work_mode_counts, color="#6b7280")
        if stats.seniority_counts:
            c4.markdown("**Seniority**")
            c4.bar_chart(stats.seniority_counts, color="#6b7280")
    with tabs[3]:
        if rn.questions_and_answers:
            st.markdown("**Clarifying questions**")
            for qa in rn.questions_and_answers:
                st.markdown(f"- **Q:** {qa.question}  \n  **A:** {qa.answer}")
        else:
            st.markdown("No clarifying questions were needed.")
        st.markdown(f"**Plan review:** {rn.plan_review}")
        st.markdown(f"**Search attempts** ({rn.broadening_retries_used} broadening retries used, max 2)")
        for a in rn.search_attempts:
            with st.expander(f"Attempt {a.attempt}: {a.new_unique_postings} new unique · "
                             f"{a.relevant_total} relevant total"):
                st.write(a.plan_summary)
                st.dataframe(a.tool_calls, width="stretch")
        st.markdown(f"**Postings:** {rn.postings_fetched_unique} unique fetched · {rn.postings_relevant} relevant · "
                    f"{rn.postings_analysed} analysed in {rn.analysis_batches} parallel batch(es)")
        for title, items in (("Assumptions", rn.assumptions), ("Data limitations", rn.data_limitations),
                             ("Errors handled", rn.errors), ("LLM retries / guards", rn.llm_events)):
            if items:
                st.markdown(f"**{title}**")
                for x in items:
                    st.markdown(f"- {x}")
    with tabs[4]:
        st.caption("Every number in the brief comes from one of these facts, computed in Python from the postings.")
        st.dataframe([{"id": f.id, "statement": f.statement, "postings": f.n_postings, "confidence": f.confidence,
                       "why": f.confidence_reason} for f in b.facts], width="stretch", hide_index=True)
        postings = step.values.get("postings", {})
        rel = step.values.get("relevant_ids", [])
        st.markdown(f"**Source postings** ({len(rel)} relevant)")
        st.dataframe([{"title": postings[i]["title"], "company": postings[i]["company"],
                       "location": postings[i]["location"], "created": (postings[i]["created"] or "")[:10],
                       "salary_min": postings[i]["salary_min"], "salary_max": postings[i]["salary_max"],
                       "estimated": postings[i]["salary_is_predicted"], "url": postings[i]["url"]}
                      for i in rel if i in postings],
                     width="stretch", hide_index=True,
                     column_config={"url": st.column_config.LinkColumn("link", display_text="open")})
    with tabs[5]:
        st.download_button("Download brief (JSON)", json.dumps(step.brief, indent=2, ensure_ascii=False),
                           file_name="market_brief.json", mime="application/json")
        st.download_button("Download brief (Markdown)", step.markdown or "", file_name="market_brief.md",
                           mime="text/markdown")
        with st.expander("Preview Markdown"):
            st.markdown(step.markdown or "")
