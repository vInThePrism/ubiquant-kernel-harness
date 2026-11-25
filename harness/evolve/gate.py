"""Validate a verifier rule before it may join the harness.

A rule passes only if it
  1. imports nothing beyond the analysis API and pure stdlib (it runs inside the driver);
  2. flags every bad fixture (the concrete failing kernel is always one of them);
  3. stays silent on every good fixture and on the whole known-good corpus;
  4. answers each file within the time budget.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import time

ALLOWED_IMPORTS = {"re", "math", "itertools", "collections", "functools", "dataclasses", "typing", "__future__",
                   "harness.rules", "harness.rules.api"}
BANNED_CALLS = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "breakpoint"}
TIME_BUDGET_S = 2.0


def static_violations(path: Path) -> list[str]:
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError as exc:
        return [f"syntax: {exc}"]
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [f"import {a.name}" for a in node.names if a.name not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod not in ALLOWED_IMPORTS:
                out.append(f"from {mod} import ...")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            out.append(f"call {node.func.id}()")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            out.append(f"dunder attribute {node.attr}")
    return out


def _lang_of(path: Path) -> str:
    return "cute" if path.suffix == ".py" else "cuda"


def gate(rule_path: Path, fixtures: Path, corpus: list[Path], repo: Path) -> dict:
    from harness import rules

    report = dict(rule=str(rule_path), ok=False, static=static_violations(rule_path), bad_missed=[], good_flagged=[],
                  corpus_flagged=[], slow=[], bad_checked=0, good_checked=0, corpus_checked=0)
    if report["static"]:
        report["error"] = "rule uses forbidden imports or calls"
        return report
    try:
        module = rules.load(rule_path)
    except Exception as exc:  # noqa: BLE001 - agent-written module: any failure rejects it
        report["error"] = f"load: {type(exc).__name__}: {exc}"
        return report
    report["id"], report["severity"] = module.RULE["id"], module.RULE["severity"]
    rel = lambda p: str(p.relative_to(repo)) if p.is_relative_to(repo) else str(p)  # noqa: E731

    def findings(path):
        start = time.perf_counter()
        try:
            out = rules.run(path.read_text(), _lang_of(path), rules=[module])
        except Exception as exc:  # noqa: BLE001
            out = [dict(line=0, message=f"rule crashed: {type(exc).__name__}: {exc}", crash=True)]
        if time.perf_counter() - start > TIME_BUDGET_S:
            report["slow"].append(rel(path))
        return out

    bad = sorted((fixtures / "bad").glob("*"))
    good = sorted((fixtures / "good").glob("*"))
    for path in bad:
        report["bad_checked"] += 1
        hits = findings(path)
        if not hits or any(h.get("crash") for h in hits):
            report["bad_missed"].append(rel(path))
    for path in good:
        report["good_checked"] += 1
        if hits := findings(path):
            report["good_flagged"].append(dict(file=rel(path), first=hits[0]))
    fixture_set = {p.resolve() for p in good}
    for path in corpus:
        if path.resolve() in fixture_set or _lang_of(path) != module.RULE["lang"] and module.RULE["lang"] != "any":
            continue
        report["corpus_checked"] += 1
        if hits := findings(path):
            report["corpus_flagged"].append(dict(file=rel(path), first=hits[0]))
    problems = []
    if not bad:
        problems.append("no bad fixture")
    if not good:
        problems.append("no good fixture")
    for key in ("bad_missed", "good_flagged", "corpus_flagged", "slow"):
        if report[key]:
            problems.append(f"{key}: {len(report[key])}")
    report["ok"] = not problems
    if problems:
        report["error"] = "; ".join(problems)
    return report


def gate_isolated(rule_path: Path, fixtures: Path, repo: Path, timeout_s: int = 120) -> dict:
    """Run the gate in a child interpreter so an agent-written rule cannot hang or alter the driver."""
    cmd = [sys.executable, "-m", "harness.evolve", "gate", "--rule", str(rule_path), "--fixtures", str(fixtures),
           "--repo", str(repo)]
    try:
        p = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
                           timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return dict(rule=str(rule_path), ok=False, error=f"gate timed out after {timeout_s}s")
    for line in reversed(p.stdout.splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return dict(rule=str(rule_path), ok=False, error=(p.stderr or "no gate output")[-800:])
