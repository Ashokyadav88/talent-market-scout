"""End-to-end graph tests (offline). Each maps to an assessment requirement."""
from __future__ import annotations

from conftest import FakeAdzuna, FakeLLM, make_raw_posting, make_session
from talent_scout.graph import build_graph
from talent_scout.memory import load_preferences
from talent_scout.models import MarketBrief


def _pool(n, where="Bangalore", **kw):
    return {where: [make_raw_posting(i, **kw) for i in range(n)]}


def test_graph_structure_has_required_nodes_and_conditional_edges():
    g = build_graph().get_graph()
    nodes = set(g.nodes)
    for n in ["intake", "clarify", "plan", "review_plan", "fetch", "broaden", "prepare_analysis",
              "analyse_batch", "write_brief"]:
        assert n in nodes
    conditional_sources = {e.source for e in g.edges if e.conditional}
    assert {"intake", "fetch", "plan", "prepare_analysis"} <= conditional_sources


def test_clear_request_goes_straight_through(settings):
    api = FakeAdzuna(_pool(45))
    s = make_session(settings, FakeLLM(), api)
    step = s.start("Data Analyst, Bangalore")
    assert step.kind == "done"
    brief = MarketBrief.model_validate(step.brief)
    assert brief.run_notes.questions_and_answers == []
    assert brief.run_notes.postings_analysed == 45
    assert brief.currency == "INR"
    assert "Applying your answers" not in s.progress_log


def test_ambiguous_request_pauses_and_resumes_on_same_thread(settings):
    api = FakeAdzuna(_pool(60, where="Austin", title="Software Engineer", salary=(90000, 130000)))
    s = make_session(settings, FakeLLM(), api)
    step = s.start("Engineer, Texas")
    assert step.kind == "clarify"
    assert 1 <= len(step.payload["questions"]) <= 3
    thread = s.thread_id
    # Nothing was fetched before the pause.
    assert api.requests == []
    snap = s.graph.get_state(s.config)
    assert snap.next == ("clarify",)
    step = s.resume({"0": "Software engineer", "1": "Austin"})
    assert s.thread_id == thread
    assert step.kind == "done"
    brief = MarketBrief.model_validate(step.brief)
    qa = brief.run_notes.questions_and_answers
    assert [x.answer for x in qa] == ["Software engineer", "Austin"]
    assert brief.role == "Software Engineer" and brief.currency == "USD"


def test_vague_answers_do_not_loop_forever(settings):
    api = FakeAdzuna(_pool(60, where="Austin", title="Software Engineer"))
    s = make_session(settings, FakeLLM(clear_after_answers=False), api)
    step = s.start("Engineer, Texas")
    rounds = 0
    while step.kind == "clarify":
        rounds += 1
        assert rounds <= settings.max_clarify_rounds + 1
        step = s.resume("not sure")
    assert step.kind == "done"
    brief = MarketBrief.model_validate(step.brief)
    assert rounds == settings.max_clarify_rounds
    assert any("still ambiguous" in a for a in brief.run_notes.assumptions)


def test_too_few_postings_broadens_at_most_twice_then_continues(settings):
    api = FakeAdzuna({"Tiny Town": [make_raw_posting(i, title="Underwater Basket Weaver", salary=None)
                                    for i in range(3)]})
    llm = FakeLLM(broaden_to="Tiny Town")  # broadening never finds more
    s = make_session(settings, llm, api)
    step = s.start("zzz basket weaver, Tiny Town")
    assert step.kind == "done"
    brief = MarketBrief.model_validate(step.brief)
    rn = brief.run_notes
    assert rn.broadening_retries_used == 2
    assert len(rn.search_attempts) == 3
    assert rn.stopped_with_too_few_postings is True
    assert rn.postings_analysed == 3
    assert brief.recommendations.salary_band.low is None  # no salaries -> no invented band
    assert all(i.confidence == "Low" for i in brief.insights)
    assert "Too few postings" in step.markdown


def test_broadening_recovers_when_wider_area_has_data(settings):
    pool = {"Austin": [make_raw_posting(i, title="Software Engineer") for i in range(5)],
            "Texas": [make_raw_posting(100 + i, title="Software Engineer") for i in range(60)]}
    s = make_session(settings, FakeLLM(broaden_to="Texas"), FakeAdzuna(pool))
    step = s.start("Software Engineer, Austin")
    brief = MarketBrief.model_validate(step.brief)
    assert brief.run_notes.broadening_retries_used == 1
    assert brief.run_notes.stopped_with_too_few_postings is False
    assert brief.run_notes.postings_analysed == 55  # 5 (Austin) + one 50-result page (Texas), merged


def test_more_than_200_postings_are_batched_in_parallel(settings):
    # 260 postings across 2 title variants' pages; our fake returns 50 per page.
    pool = {"Bangalore": [make_raw_posting(i, company=f"Co {i}") for i in range(260)]}
    llm = FakeLLM()

    class PagingLLM(FakeLLM):
        def with_tools(self, tools, messages):
            from langchain_core.messages import AIMessage
            if messages[-1].type == "tool":
                return AIMessage(content="done")
            calls = [{"name": "search_jobs", "id": f"p{p}", "args": {"what": "data analyst", "where": "Bangalore",
                                                                    "country": "in", "page": p}}
                     for p in range(1, 7)]
            return AIMessage(content="", tool_calls=calls)

    llm = PagingLLM()
    s = make_session(settings, llm, FakeAdzuna(pool))
    step = s.start("Data Analyst, Bangalore")
    brief = MarketBrief.model_validate(step.brief)
    assert brief.run_notes.postings_fetched_unique == 260
    assert brief.run_notes.analysis_batches == 6  # ceil(260 / 50)
    assert sum(1 for c in llm.calls if c.startswith("analyse batch")) == 6
    assert brief.run_notes.postings_analysed == 260


def test_api_errors_do_not_crash(settings):
    api = FakeAdzuna({}, always_status=500)
    s = make_session(settings, FakeLLM(), api)
    step = s.start("Data Analyst, Bangalore")
    assert step.kind == "done"
    brief = MarketBrief.model_validate(step.brief)
    assert brief.run_notes.postings_analysed == 0
    assert any("HTTP 500" in e or "failed" in e for e in brief.run_notes.errors)
    assert "No relevant" in brief.summary


def test_llm_failures_fall_back_without_crashing(settings):
    api = FakeAdzuna(_pool(50))
    llm = FakeLLM(fail_labels=("plan", "analyse", "write brief"), tool_calls=False)
    s = make_session(settings, llm, api)
    step = s.start("Data Analyst, Bangalore")
    brief = MarketBrief.model_validate(step.brief)
    assert brief.run_notes.postings_analysed == 50
    # keyword skill scan still finds skills
    assert "SQL" in brief.recommendations.top_skills
    assert brief.hiring_outlook.rating in ("Favourable", "Competitive", "Hard to fill")


def test_brief_guards_hallucinated_numbers_and_unknown_facts(settings):
    s = make_session(settings, FakeLLM(), FakeAdzuna(_pool(40)))
    brief = MarketBrief.model_validate(s.start("Data Analyst, Bangalore").brief)
    texts = " ".join(i.text for i in brief.insights)
    assert "999" not in texts
    assert "Ghost insight" not in texts
    for ins in brief.insights:
        assert ins.fact_ids and ins.n_postings > 0
    assert any("not found in cited facts" in e for e in brief.run_notes.llm_events)


def test_skills_merged_and_counted_once_per_posting(settings):
    s = make_session(settings, FakeLLM(), FakeAdzuna(_pool(40)))
    brief = MarketBrief.model_validate(s.start("Data Analyst, Bangalore").brief)
    skills = dict(brief.market_stats.top_skills)
    assert skills["PostgreSQL"] == 40  # "postgres" canonicalised
    assert "Postgres" not in skills
    assert max(skills.values()) <= 40


def test_plan_review_pause_approve_and_edit(settings):
    pool = {"Bangalore": [make_raw_posting(i) for i in range(40)],
            "Mysore": [make_raw_posting(500 + i, location="Mysore") for i in range(35)]}
    api = FakeAdzuna(pool)
    s = make_session(settings, FakeLLM(), api)
    step = s.start("Data Analyst, Bangalore", review_plan=True)
    assert step.kind == "plan_review"
    assert api.requests == []  # nothing fetched before approval
    step = s.resume({"action": "edit", "plan": {"location": "Mysore"}})
    brief = MarketBrief.model_validate(step.brief)
    assert "edited by user" in brief.run_notes.plan_review
    assert all(r.url.params.get("where") == "Mysore" for r in api.requests)


def test_long_term_memory_remembers_currency_across_runs(settings):
    from talent_scout.memory import make_store
    store = make_store(settings.memory_file)
    s = make_session(settings, FakeLLM(), FakeAdzuna(_pool(40)), store=store)
    s.start("Data Analyst, Bangalore")
    prefs = load_preferences(store, "default")
    assert prefs["currency"] == "INR" and prefs["country_code"] == "in"
    # Persisted to disk -> a brand-new store (new process) sees it.
    store2 = make_store(settings.memory_file)
    assert load_preferences(store2, "default")["currency"] == "INR"
