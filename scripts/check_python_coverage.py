#!/usr/bin/env python3
"""Enforce separate Python statement, branch, and 100% public symbol coverage gates."""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "src" / "model_structure_viewer"


def audit_public_symbols(files_data: dict[str, dict]) -> tuple[int, list[str]]:
    """Audit execution of every module-level public function and class public method.

    Excludes ellipsis-only Protocol/abstract stubs.
    """
    total = 0
    missed: list[str] = []
    # Normalize coverage keys by resolved path for cross-platform lookup.
    executed_by_path: dict[Path, set[int]] = {}
    for raw_path, info in files_data.items():
        resolved = Path(raw_path).resolve()
        executed_by_path[resolved] = set(info.get("executed_lines", []))

    for py_file in sorted(PKG_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        executed = executed_by_path.get(py_file.resolve(), set())
        containers: list[tuple[str, list[ast.stmt]]] = [("", tree.body)]
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                containers.append((f"{node.name}.", node.body))
        for prefix, body in containers:
            for node in body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if node.name.startswith("_"):
                    continue
                stmts = [
                    stmt
                    for stmt in node.body
                    if not (
                        isinstance(stmt, ast.Expr)
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str)
                    )
                ]
                is_ellipsis_stub = (
                    len(stmts) == 1
                    and isinstance(stmts[0], ast.Expr)
                    and isinstance(stmts[0].value, ast.Constant)
                    and stmts[0].value.value is Ellipsis
                )
                if is_ellipsis_stub:
                    continue
                total += 1
                start_line = stmts[0].lineno if stmts else node.lineno
                end_line = node.end_lineno or start_line
                if not (executed & set(range(start_line, end_line + 1))):
                    rel = py_file.relative_to(REPO_ROOT)
                    missed.append(f"{rel}:{node.lineno} {prefix}{node.name}")
    return total, missed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check Python statement, branch, and 100% public symbol coverage thresholds."
    )
    parser.add_argument("--min-stmt", type=float, default=95.0, help="Minimum statement coverage percent.")
    parser.add_argument("--min-branch", type=float, default=95.0, help="Minimum branch coverage percent.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        json_path = Path(tmp) / "coverage.json"
        subprocess.run([sys.executable, "-m", "coverage", "json", "-o", str(json_path)], check=True)
        report = json.loads(json_path.read_text(encoding="utf-8"))

    totals = report["totals"]
    stmts = totals["num_statements"]
    cov_stmts = totals["covered_lines"]
    branches = totals["num_branches"]
    cov_branches = totals["covered_branches"]
    stmt_pct = (100.0 * cov_stmts / stmts) if stmts else 100.0
    branch_pct = (100.0 * cov_branches / branches) if branches else 100.0
    combined_pct = totals["percent_covered"]

    pub_total, pub_missed = audit_public_symbols(report.get("files", {}))
    pub_hit = pub_total - len(pub_missed)

    print(f"Python Statements:     {cov_stmts}/{stmts} ({stmt_pct:.2f}%, gate >= {args.min_stmt:.1f}%)")
    print(f"Python Branches:       {cov_branches}/{branches} ({branch_pct:.2f}%, gate >= {args.min_branch:.1f}%)")
    print(f"Python Combined:       {combined_pct:.2f}%")
    print(f"Python Public Symbols: {pub_hit}/{pub_total} (gate = 100%)")

    failed = False
    if stmt_pct < args.min_stmt:
        print(f"FAIL: statement coverage {stmt_pct:.2f}% < {args.min_stmt:.1f}%", file=sys.stderr)
        failed = True
    if branch_pct < args.min_branch:
        print(f"FAIL: branch coverage {branch_pct:.2f}% < {args.min_branch:.1f}%", file=sys.stderr)
        failed = True
    if pub_total == 0 or pub_missed:
        print(f"FAIL: uncovered Python public symbols ({len(pub_missed)}):", file=sys.stderr)
        for sym in pub_missed:
            print(f"  - {sym}", file=sys.stderr)
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
