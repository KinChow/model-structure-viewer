#!/usr/bin/env python3
"""Enforce separate Python statement and branch coverage gates from a coverage.py data file."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Check separate Python statement and branch coverage thresholds.")
    parser.add_argument("--min-stmt", type=float, default=95.0, help="Minimum statement coverage percent.")
    parser.add_argument("--min-branch", type=float, default=90.0, help="Minimum branch coverage percent.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        json_path = Path(tmp) / "coverage.json"
        subprocess.run([sys.executable, "-m", "coverage", "json", "-o", str(json_path)], check=True)
        totals = json.loads(json_path.read_text(encoding="utf-8"))["totals"]

    stmts = totals["num_statements"]
    cov_stmts = totals["covered_lines"]
    branches = totals["num_branches"]
    cov_branches = totals["covered_branches"]
    stmt_pct = (100.0 * cov_stmts / stmts) if stmts else 100.0
    branch_pct = (100.0 * cov_branches / branches) if branches else 100.0
    combined_pct = totals["percent_covered"]

    print(f"Python Statements: {cov_stmts}/{stmts} ({stmt_pct:.2f}%, gate >= {args.min_stmt:.1f}%)")
    print(f"Python Branches:   {cov_branches}/{branches} ({branch_pct:.2f}%, gate >= {args.min_branch:.1f}%)")
    print(f"Python Combined:   {combined_pct:.2f}%")

    failed = False
    if stmt_pct < args.min_stmt:
        print(f"FAIL: statement coverage {stmt_pct:.2f}% < {args.min_stmt:.1f}%", file=sys.stderr)
        failed = True
    if branch_pct < args.min_branch:
        print(f"FAIL: branch coverage {branch_pct:.2f}% < {args.min_branch:.1f}%", file=sys.stderr)
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
