"""Pre-commit secret scan.

Checks every file git would commit for the actual key values from .env (and for
common key patterns). Prints only file names and pattern names - never the
secrets themselves.

    python scripts/secret_scan.py
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
GIT = "git"
for cand in (r"C:\Program Files\Git\cmd\git.exe",):
    if Path(cand).exists():
        GIT = cand

PATTERNS = {"google_api_key": re.compile(r"AIza[0-9A-Za-z_\-]{30,}")}


def main() -> int:
    secrets = {k: v for k, v in dotenv_values(ROOT / ".env").items()
               if v and len(v) >= 6 and k in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY")}
    files = subprocess.run([GIT, "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.split("\n")
    bad = 0
    for f in filter(None, files):
        path = ROOT / f
        if f.lower().endswith(".pdf"):
            print(f"FORBIDDEN FILE: {f}")
            bad += 1
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for name, val in secrets.items():
            if val in text:
                print(f"SECRET {name} found in {f}")
                bad += 1
        for name, rx in PATTERNS.items():
            if rx.search(text):
                print(f"PATTERN {name} found in {f}")
                bad += 1
    print(f"Scanned {len([f for f in files if f])} files: " + ("CLEAN" if not bad else f"{bad} PROBLEM(S)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
