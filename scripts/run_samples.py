"""Record the two required sample runs into samples/ using LIVE APIs.

    python scripts/run_samples.py            # both
    python scripts/run_samples.py clear      # only the clear request

The ambiguous run genuinely pauses at interrupt(); the scripted answers are then
sent back with Command(resume=...) on the same thread, exactly as a user would.
Answers used are recorded in transcript.json.

Approximate API usage per run: ~6-9 Gemini requests, 2-9 Adzuna requests.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from talent_scout.cli import main  # noqa: E402

RUNS = {
    "clear": ["Data Analyst, Bangalore", "--save", str(ROOT / "samples" / "01_clear_data_analyst_bangalore")],
    "ambiguous": ["Engineer, Texas", "--answers", "Software engineer", "Austin",
                  "--save", str(ROOT / "samples" / "02_ambiguous_engineer_texas")],
}

if __name__ == "__main__":
    which = sys.argv[1:] or list(RUNS)
    code = 0
    for name in which:
        print(f"\n===== Sample run: {name} =====")
        code |= main(RUNS[name] + ["--user", f"sample-{name}"])
    raise SystemExit(code)
