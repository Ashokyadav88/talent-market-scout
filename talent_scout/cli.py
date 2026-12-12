"""Command-line interface.

Interactive:
    python -m talent_scout "Engineer, Texas"
    python -m talent_scout "Data Analyst, Bangalore" --review-plan

Scripted (used to record sample runs; answers are given up front, but the graph
still genuinely pauses with interrupt() and is resumed with Command(resume=...)):
    python -m talent_scout "Engineer, Texas" --answers "Software engineer" "Austin" --save samples/engineer_texas
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .runner import ScoutSession


def _save(folder: Path, request: str, step, transcript: list[dict], session: ScoutSession) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(json.dumps(step.brief, indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "brief.md").write_text(step.markdown or "", encoding="utf-8")
    (folder / "transcript.json").write_text(json.dumps({
        "request": request,
        "pauses": transcript,
        "graph_steps": session.progress_log,
        "clarifying_questions_asked": sum(len(t["questions"]) for t in transcript if t["type"] == "clarify"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved brief.json, brief.md and transcript.json to {folder}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="talent_scout", description="Talent Market Scout Agent")
    ap.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--review-plan", action="store_true", help="Pause to approve/edit the search plan")
    ap.add_argument("--answers", nargs="*", help="Pre-supplied answers to clarifying questions (non-interactive)")
    ap.add_argument("--save", help="Folder to save brief.json / brief.md / transcript.json")
    ap.add_argument("--user", default="default", help="User id for long-term memory")
    args = ap.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    except Exception:  # noqa: BLE001
        pass

    session = ScoutSession.create(user_id=args.user, progress=lambda m: print(f"  ... {m}"))
    budget = session.context.client.budget
    print(f"Adzuna live-call budget: {budget.used()} used of {budget.limit} "
          f"(cache-only mode: {'on' if session.settings.adzuna_cache_only else 'off'})")
    canned = list(args.answers or [])
    transcript: list[dict] = []

    print(f"Request: {args.request}")
    step = session.start(args.request, review_plan=args.review_plan)
    while step.kind != "done":
        if step.kind == "clarify":
            qs = step.payload["questions"]
            print("\nThe agent needs clarification:")
            answers = {}
            for i, q in enumerate(qs):
                print(f"  Q{i + 1}: {q}")
                a = canned.pop(0) if canned else (input("  > ") if sys.stdin.isatty() else "")
                if args.answers is not None:
                    print(f"  A{i + 1}: {a}")
                answers[str(i)] = a
            transcript.append({"type": "clarify", "questions": qs, "answers": [answers[str(i)] for i in range(len(qs))]})
            step = session.resume(answers)
        elif step.kind == "plan_review":
            print("\nProposed search plan:\n" + json.dumps(step.payload["plan"], indent=2))
            a = input("Approve? [Y = approve / or type new comma-separated title variants] ") \
                if sys.stdin.isatty() else "y"
            if a.strip().lower() in ("", "y", "yes"):
                decision = {"action": "approve"}
            else:
                decision = {"action": "edit", "plan": {"title_variants": [t.strip() for t in a.split(",")]}}
            transcript.append({"type": "plan_review", "plan": step.payload["plan"], "decision": decision})
            step = session.resume(decision)
        else:
            print(f"Unexpected pause type: {step.kind}")
            return 1

    print("\n" + (step.markdown or "(no brief)"))
    print(f"Adzuna live calls this run: {session.context.client.calls_made}; "
          f"total used: {budget.used()} of {budget.limit}")
    if args.save:
        _save(Path(args.save), args.request, step, transcript, session)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
