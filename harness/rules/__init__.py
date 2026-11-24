"""Verifier rules that grow from concrete failures (harness self-evolution).

A rule is one module `harness/rules/active/<id>.py`:

    RULE = {"id": "...", "lang": "cuda", "severity": "error"|"warning",
            "summary": "one line", "origin": "archive/failures/<slug>/<id> or 'seed'"}
    def check(ctx: api.Context) -> list[tuple[int, str]]   # (offset into ctx.code, message)

Every active rule has fixtures in `harness/rules/fixtures/<id>/{bad,good}/*`: concrete kernels it
must flag / must accept. `tests/test_rules.py` and `python -m harness.evolve gate` replay them,
plus the known-good corpus (seeds, current solutions, accepted candidates), on every change.
Agents propose rules under `harness/rules/proposed/<failure-id>/`; a human runs `evolve accept`.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from . import api

ROOT = Path(__file__).resolve().parent
ACTIVE = ROOT / "active"
FIXTURES = ROOT / "fixtures"


def load(path: Path):
    spec = importlib.util.spec_from_file_location(f"harness_rule_{path.stem.replace('-', '_')}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rule = getattr(module, "RULE", None)
    if not isinstance(rule, dict) or not callable(getattr(module, "check", None)):
        raise ValueError(f"{path}: expected RULE dict and check(ctx)")
    missing = {"id", "lang", "severity", "summary", "origin"} - rule.keys()
    if missing or rule["severity"] not in ("error", "warning"):
        raise ValueError(f"{path}: RULE needs id/lang/severity(error|warning)/summary/origin")
    return module


def active_rules(directory: Path = ACTIVE):
    return [load(p) for p in sorted(directory.glob("*.py")) if not p.name.startswith("_")]


def apply(module, ctx: api.Context):
    out = []
    for pos, message in module.check(ctx) or ():
        out.append(dict(rule=module.RULE["id"], severity=module.RULE["severity"],
                        line=api.line_of(ctx.code, pos), message=str(message)[:400]))
    return out


def run(source: str, lang: str, plan: dict | None = None, rules=None):
    """Findings of every active rule for this language, most severe first."""
    ctx = api.Context(source, lang, plan)
    findings = []
    for module in rules if rules is not None else active_rules():
        if module.RULE["lang"] in (lang, "any"):
            findings += apply(module, ctx)
    return sorted(findings, key=lambda f: (f["severity"] != "error", f["line"]))
