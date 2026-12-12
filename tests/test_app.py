"""Headless UI test of the Streamlit dashboard (no browser, no network).

A ScoutSession built with the fake LLM + fake Adzuna backend is injected into
st.session_state, then the clarify pause -> resume -> brief flow is driven through
the real widgets.
"""
from __future__ import annotations

import os
from pathlib import Path

from conftest import FakeAdzuna, FakeLLM, make_raw_posting, make_session
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_dashboard_clarify_then_brief(settings, monkeypatch):
    for k in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        monkeypatch.setenv(k, "dummy")
    pool = {"Austin": [make_raw_posting(i, title="Software Engineer", salary=(90000, 130000), location="Austin")
                       for i in range(40)]}
    session = make_session(settings, FakeLLM(), FakeAdzuna(pool))

    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["scout"] = session
    at.run()
    assert not at.exception

    at.text_input[0].input("Engineer, Texas")
    at.button[0].click()  # "Run agent" (form submit)
    at.run()
    assert not at.exception
    # Paused: the clarifying questions are rendered as inputs.
    labels = [t.label for t in at.text_input]
    assert any("kind of engineer" in lbl for lbl in labels)

    q_inputs = [t for t in at.text_input if t.label != "Hiring request"]
    q_inputs[0].input("Software engineer")
    q_inputs[1].input("Austin")
    submit = [b for b in at.button if "resume" in b.label.lower()][0]
    submit.click()
    at.run()
    assert not at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "Hiring outlook" in md
    assert any(m.label == "Postings analysed" for m in at.metric)
    os.environ.pop("GOOGLE_API_KEY", None)
