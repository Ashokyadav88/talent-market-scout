"""Environment sanity check.

Run:  python scripts/check_env.py

Verifies that every library the agent needs imports correctly and that the
API keys are *present* in .env. It never prints key values.
"""
from __future__ import annotations

import importlib
import inspect
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ok = True
    print(f"Python {sys.version.split()[0]}")
    for mod in ["langgraph", "langchain", "langchain_core", "langchain_google_genai",
                "pydantic", "streamlit", "httpx", "dotenv"]:
        try:
            m = importlib.import_module(mod)
            print(f"  [ok] {mod} {getattr(m, '__version__', '')}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"  [FAIL] {mod}: {exc}")

    # The exact LangGraph primitives the assessment requires.
    from langgraph.checkpoint.memory import MemorySaver  # noqa: F401
    from langgraph.graph import StateGraph  # noqa: F401
    from langgraph.store.memory import InMemoryStore  # noqa: F401
    from langgraph.types import Command, Send, interrupt
    print("  [ok] interrupt", inspect.signature(interrupt))
    print("  [ok] Command / Send available:", Command.__name__, Send.__name__)

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    for key in ["GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"]:
        present = bool(os.getenv(key))
        print(f"  [{'ok' if present else 'MISSING'}] {key} {'set' if present else 'not set in .env'}")
        ok = ok and present
    print("ALL GOOD" if ok else "Some checks failed (see above).")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
