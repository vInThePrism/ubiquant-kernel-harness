"""KOPE-Mem dual representation: every attempt is one JSON Case (source of truth) plus one
append-only Markdown Journal entry.

Case fields follow KOPE (Chen et al., arXiv 2608.25570, "Dual representations"): operator and
input scene, optimization thought (+ thought identifier, optimization layer), before/after code,
compiler or runtime feedback, correctness, absolute speedup, confidence, session, step and
`prev_case_id`. `effect` is the observed step-outcome label from r_v = a_v / a_prev(v):
effective r >= 1.05, partial 1 <= r < 1.05, ineffective 0.85 <= r < 1, negative r < 0.85;
correctness stays a separate field and an incorrect Case never promotes the incumbent.

Extension (not in KOPE): `case_speedups` keeps the per-shape step ratio, because on this
contest a decision is often right for long contexts and wrong for short ones.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re

# The change-priority layers in AGENTS.md ("算法/精度 > 数据搬运 > tensor core > 流水线/tile > 启动参数").
LAYERS = {
    "precision-split": "algorithm", "fusion": "algorithm", "shape-dispatch": "algorithm",
    "memory-layout": "data-movement",
    "tensor-core": "tensor-core",
    "tiling": "schedule", "pipeline": "schedule",
    "launch": "launch",
    "baseline": "baseline",
}
INVALID_STATUSES = {"Schedule Error", "Rule Error"}
STOP = set("a an the to of for in on with and or by from into is be use using via at as per than".split())


def layer_of(change_class: str | None) -> str:
    return LAYERS.get(change_class or "", "other")


def thought_id(change_class: str | None, hypothesis: str | None) -> str:
    """Same idea with different numbers -> same id ("split KV 16" and "split KV 32" -> tiling/split-kv-n)."""
    words = re.findall(r"[a-z][a-z0-9_]*|\d+|[一-鿿]{1,4}", (hypothesis or "").lower())
    words = ["n" if w.isdigit() else w for w in words if w not in STOP][:4]
    return f"{change_class or 'other'}/" + "-".join(words or ["unspecified"])


def effect_label(r: float | None) -> str | None:
    if r is None:
        return None
    return "effective" if r >= 1.05 else "partial" if r >= 1.0 else "ineffective" if r >= 0.85 else "negative"


@dataclass
class Case:
    case_id: str                      # "<operator>/<ts>"
    operator: str
    lang: str
    ts: str
    session: str                      # contest / mode / measurement scope
    step: int                         # attempt index within the session
    prev_case_id: str | None
    thought: str
    thought_id: str
    layer: str
    change_class: str
    scene: dict = field(default_factory=dict)            # backend, scope, measured case names
    code_before: str | None = None                        # repo-relative paths, not copies
    code_after: str | None = None
    feedback: dict = field(default_factory=dict)          # status, reason, rule findings, diagnosis, evidence path
    correct: bool | None = None
    total_us: float | None = None
    speedup: float | None = None                          # a_v: session baseline time / this time (0 if incorrect)
    step_ratio: float | None = None                       # r_v = a_v / a_prev(v)
    effect: str | None = None
    outcome: str = "unknown"                              # effect label, or incorrect / invalid
    confidence: float = 0.5
    case_us: dict = field(default_factory=dict)
    case_speedups: dict = field(default_factory=dict)     # extension: per-shape step ratio vs predecessor
    interpretation: str | None = None                     # the agent's mechanism claim (not certified)
    diagnosis: list = field(default_factory=list)         # profiler bottleneck classes of this candidate
    tags: list = field(default_factory=list)              # schedule mechanisms
    failure: str | None = None                            # archive/failures/... when kept as a concrete failure
    decision: str | None = None
    code_sha: str | None = None                           # sha256 of code_after, to find the incumbent's Case

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1)


def _cases_us(row) -> dict:
    out = {}
    for c in (row.get("local_cases") or []) + (row.get("cases") or []):
        name, us = c.get("name") or c.get("case"), c.get("median_us") or c.get("runtime_us")
        if name and isinstance(us, (int, float)) and us > 0:
            out.setdefault(name, float(us))
    return out


def _confidence(row) -> float:
    """c_v: how much one measurement can be trusted (documented heuristic; KOPE leaves this to the recorder)."""
    status = str(row.get("status") or "")
    if row.get("decision") == "keep":
        return 1.0                     # confirmed against the incumbent with the noise margin
    if status == "Unconfirmed":
        return 0.4                     # paired recheck disagreed
    if row.get("decision") == "invalid":
        return 0.9                     # compile / correctness verdicts are near-deterministic
    if row.get("screen_decision"):
        return 0.6                     # screened out on few samples
    return 0.7


def _diagnosis(repo: Path, row) -> list:
    ev = row.get("evidence")
    p = repo / ev if ev else None
    if not p or not p.is_file():
        return []
    try:
        fb = json.loads(p.read_text()).get("feedback", {})
    except ValueError:
        return []
    return sorted({l.get("class") for l in (fb.get("profile") or {}).get("launches", []) if l.get("class")})


def _tags(path: Path, lang: str) -> list:
    try:
        from harness.loop.zoo import mechanisms
        from harness.schedule import lower
        _, sch = lower(path.read_text(), lang)
        return sorted(mechanisms(sch)) if sch else []
    except Exception:  # noqa: BLE001 - older archived sources may not lower
        return []


def from_round(repo: Path, row: dict, step: int, prev: Case | None, baseline_us: float | None) -> Case:
    lang = row.get("lang", "cuda")
    ext = ".py" if lang == "cute" else ".cu"
    src = repo / "archive" / "candidates" / row["slug"] / (row["ts"] + ext)
    sha = row.get("candidate_sha")
    after = str(src.relative_to(repo)) if src.is_file() and (
        not sha or hashlib.sha256(src.read_bytes()).hexdigest() == sha) else None
    status = row.get("status")
    invalid = row.get("decision") == "invalid" and (status in INVALID_STATUSES or row.get("reason") == "lint"
                                                     or str(status).upper().replace(" ", "_") == "COMPILE_ERROR")
    incorrect = row.get("decision") == "invalid" and not invalid
    total = row.get("total_us") if isinstance(row.get("total_us"), (int, float)) and row.get("total_us") > 0 else None
    correct = None if invalid else (not incorrect and total is not None) if (incorrect or total) else None
    speedup = 0.0 if incorrect else (baseline_us / total if baseline_us and total else None)
    r = None
    if speedup is not None and prev is not None:
        r = speedup / prev.speedup if prev.speedup and prev.speedup > 0 else 1.0
    elif speedup is not None:
        r = 1.0                                              # root
    case_us = _cases_us(row)
    per_case = {}
    if prev and correct and prev.case_us:
        per_case = {c: round(prev.case_us[c] / us, 4) for c, us in case_us.items() if prev.case_us.get(c)}
    eff = effect_label(r) if correct else None
    return Case(
        case_id=f"{row['slug']}/{row['ts']}", operator=row["slug"], lang=lang, ts=row["ts"],
        session=f"{row.get('contest')}/{row.get('mode')}/{row.get('scope')}", step=step,
        prev_case_id=prev.case_id if prev else None,
        thought=str(row.get("hypothesis") or "")[:400], thought_id=thought_id(row.get("change_class"), row.get("hypothesis")),
        layer=layer_of(row.get("change_class")), change_class=row.get("change_class") or "other",
        scene=dict(backend=row.get("backend"), scope=row.get("scope"), cases=sorted(case_us)),
        code_before=prev.code_after if prev else None, code_after=after,
        feedback={k: v for k, v in dict(status=status, reason=str(row.get("reason") or "")[:600] or None,
                                        rule_findings=row.get("rule_findings"), evidence=row.get("evidence"),
                                        target_case=row.get("target_case")).items() if v},
        correct=correct, total_us=total, speedup=round(speedup, 4) if speedup is not None else None,
        step_ratio=round(r, 4) if r is not None else None, effect=eff,
        outcome=eff or ("incorrect" if incorrect else "invalid" if invalid else "unmeasured"),
        confidence=_confidence(row), case_us=case_us, case_speedups=per_case,
        interpretation=row.get("mechanism"), diagnosis=_diagnosis(repo, row),
        tags=_tags(src, lang) if after else [], failure=row.get("failure"), decision=row.get("decision"),
        code_sha=sha)


def journal_entry(c: Case) -> str:
    """Append-only narrative: strategy, code change, validation status, measurements, interpretation."""
    meas = f"{c.total_us:.2f} us, a={c.speedup}, r={c.step_ratio}" if c.total_us else "no timing"
    if c.case_speedups:
        meas += "; per shape r: " + ", ".join(f"{k}={v:.3f}" for k, v in sorted(c.case_speedups.items()))
    return (f"\n## {c.case_id}  [{c.outcome}]  step {c.step}  ({c.session})\n"
            f"- strategy ({c.layer} / {c.thought_id}): {c.thought}\n"
            f"- code change: {c.code_before or '(root)'} -> {c.code_after or '(not archived)'}\n"
            f"- validation: {c.feedback.get('status')}; correct={c.correct}"
            + (f"; {c.feedback['reason'][:200]}" if c.feedback.get("reason") else "") + "\n"
            f"- measurements: {meas}\n"
            f"- interpretation (agent's claim): {c.interpretation or '-'}\n")


def root(repo: Path) -> Path:
    return repo / "archive" / "experience"


def write(repo: Path, c: Case) -> Path:
    d = root(repo) / "cases" / c.operator
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{c.ts}.json"
    path.write_text(c.to_json())
    j = root(repo) / "journal" / f"{c.operator}.md"
    j.parent.mkdir(parents=True, exist_ok=True)
    with j.open("a") as f:
        f.write(journal_entry(c))
    return path


def load_all(repo: Path) -> list[Case]:
    out = []
    for p in sorted((root(repo) / "cases").glob("*/*.json")):
        out.append(Case(**json.loads(p.read_text())))
    return sorted(out, key=lambda c: (c.ts, c.case_id))


def _session(row) -> str:
    return f"{row.get('contest')}/{row.get('mode')}/{row.get('scope')}"


def link(repo: Path, row: dict, existing: list[Case]) -> Case | None:
    """Case for one round, linked to its predecessor among `existing` (U(M, s, a, y) in KOPE)."""
    if not row.get("ts") or not row.get("slug"):
        return None
    session = _session(row)
    states = [c for c in existing if c.operator == row["slug"] and (c.decision == "keep" or c.change_class == "baseline")]
    sha = row.get("parent_sha") or (row.get("candidate_sha") if row.get("change_class") == "baseline" else None)
    prev = max((c for c in states if c.code_sha and c.code_sha == sha), key=lambda c: c.ts, default=None) if sha else None
    base = next((c.total_us for c in existing if c.session == session and c.operator == row["slug"]
                 and c.change_class == "baseline" and c.total_us), None)
    if base is None and row.get("change_class") == "baseline" and isinstance(row.get("total_us"), (int, float)):
        base = row["total_us"]
    step = sum(1 for c in existing if c.session == session and c.operator == row["slug"])
    c = from_round(repo, row, step, prev, base)
    if prev and prev.session != session:     # a new run re-measures the same design: lineage, no timing ratio
        c.step_ratio = 1.0 if c.speedup else c.step_ratio
        c.case_speedups = {}
        c.effect = effect_label(c.step_ratio) if c.correct else None
        c.outcome = c.effect or c.outcome
    return c


def cases_from_rounds(repo: Path, rows: list[dict]) -> list[Case]:
    """Rebuild Cases from the round log (backfill, and the fallback when no Case files exist)."""
    out: list[Case] = []
    for row in rows:
        c = link(repo, row, out)
        if c:
            out.append(c)
    return out


def record_round(repo: Path, row: dict, rounds_path: Path | None = None) -> Case | None:
    """Driver hook after every attempt: append its Case and Journal entry. Older archives without
    Case files are backfilled from the round log first so lineage is not cut."""
    existing = load_all(repo)
    if not existing and rounds_path and rounds_path.is_file():
        prior = [json.loads(l) for l in rounds_path.read_text().splitlines() if l.strip()]
        prior = [r for r in prior if r.get("ts") != row.get("ts") or r.get("slug") != row.get("slug")]
        for c in cases_from_rounds(repo, prior):
            write(repo, c)
            existing.append(c)
    c = link(repo, row, existing)
    if c:
        write(repo, c)
    return c
