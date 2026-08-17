#!/usr/bin/env python3
"""Refuse to let real data into the repository.

Run in CI and as a pre-commit hook. .gitignore is a convenience that a single
`git add -f` defeats; this is the gate. It fails on data-shaped files anywhere
outside the synthetic fixtures directory, and on identifiers that should never
appear in source.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

DATA_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".feather", ".npz",
                 ".h5", ".joblib", ".pkl", ".rds", ".sav"}
ALLOWED_PREFIXES = ("tests/fixtures/",)

# This file has to spell the forbidden patterns out in order to search for them,
# so without an exemption it reports itself on every run.
SELF = "tools/check_no_data.py"

# Patterns that indicate real study material rather than generic source.
FORBIDDEN_PATTERNS = (
    (re.compile(r"\b(?:去個資|檢體編號|孔板配置)"), "clinical or specimen document reference"),
    (re.compile(r"\bNPX_matrix\b"), "vendor export filename"),
    (re.compile(r"\b[A-Z][a-z]+Bio_[A-Z][a-z]+\d{2}\b"), "vendor export filename"),
)


def tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files"], capture_output=True, text=True, check=True
    )
    return [line for line in result.stdout.splitlines() if line]


def main() -> int:
    problems: list[str] = []
    for name in tracked_files():
        if name.startswith(ALLOWED_PREFIXES):
            continue
        path = Path(name)
        if path.suffix.lower() in DATA_SUFFIXES:
            problems.append(f"{name}: data-shaped file is tracked")
            continue
        if name == SELF:  # its own patterns are not a finding
            continue
        if path.suffix.lower() not in {".py", ".md", ".toml", ".txt", ".yaml", ".yml", ".cfg"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for pattern, reason in FORBIDDEN_PATTERNS:
            if pattern.search(text):
                problems.append(f"{name}: {reason}")
                break

    if problems:
        print("check_no_data FAILED", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    print(f"check_no_data OK ({len(tracked_files())} tracked files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
