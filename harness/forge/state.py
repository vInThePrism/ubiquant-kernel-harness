"""Milestone progress on this repo's loop: which decision rows are done, the working branch, gate
verdicts and the M0 freeze (ForgeKernel's architecture-first curriculum).

Files per problem (problems/<slug>/):
  milestone.md          the per-op milestone (student-readable; never contains oracle code)
  forge/state.json      progress: decisions, branch, gates, frozen M0 architecture, oracle
  forge/trajectory.md   objective student trajectory rendered for the teacher
  forge/meta_trajectory.jsonl  teacher steps (distill / diagnose+patch) and their results

Decision ids are D<k>.<n>: k is the milestone (M0 = architecture + orchestration). A decision is
done when a correct candidate whose round_report names it is measured; a correct but slower
candidate becomes the *milestone branch* (the next round's parent) without replacing the
incumbent, so M0 scaffolding can land before it is faster. When every decision of M<k> is done
the gate's end-to-end performance line is checked against the measured time; a passing M0 gate
freezes the architecture: later candidates that change it are rejected before the GPU until the
teacher revises M0 (patch).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

from . import REPO, gate_blocks, parse_milestone_dag, parse_target_ms
import forgekernel.milestone as _ms

# M0 architecture keys (harness.promote.decisions): partition, tile, CTA, roles, pipelines, budget
M0_KEYS = ("algorithm.family", "algorithm.partition", "tile", "block", "roles", "ctas_per_sm")
_PERF_LINE = re.compile(r"(?i)(end-to-end performance line|端到端[^:：]*)[:：][^\n]*?([≤<]=?|<=)\s*([0-9.]+)\s*(ms|us|μs)")


def paths(slug: str) -> dict[str, Path]:
    d = REPO / "problems" / slug
    return dict(milestone=d / "milestone.md", dir=d / "forge", state=d / "forge" / "state.json",
                trajectory=d / "forge" / "trajectory.md", meta=d / "forge" / "meta_trajectory.jsonl",
                diagnosis=d / "forge" / "diagnosis.md", patch=d / "forge" / "patch_report.md")


def load(slug: str) -> dict:
    p = paths(slug)["state"]
    return json.loads(p.read_text()) if p.is_file() else {}


def save(slug: str, state: dict) -> None:
    p = paths(slug)["state"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, ensure_ascii=False, indent=1))


def milestone_text(slug: str) -> str | None:
    p = paths(slug)["milestone"]
    return p.read_text(encoding="utf-8") if p.is_file() else None


def decision_blocks(text: str) -> dict[str, str]:
    sec = _ms._section_body(text, _ms.DECISIONS_SECTION, _ms.DECISIONS_ENDS)
    return {did: block.strip() for did, block in _ms._decision_blocks(sec)}


def phase(did: str) -> str:
    return "M" + did[1:].split(".")[0]


def gates(text: str) -> dict[str, dict]:
    """M<k> -> {threshold_us, text}; the end-to-end line is the machine-checkable part."""
    out = {}
    for title, body in gate_blocks(text):
        m = re.search(r"M(\d+(?:\.\d+)?)", title)
        if not m:
            continue
        perf = _PERF_LINE.search(body)
        thr = None
        if perf:
            thr = float(perf.group(3)) * (1000.0 if perf.group(4) == "ms" else 1.0)
        out["M" + m.group(1)] = dict(threshold_us=thr, text=body.strip()[:1200])
    return out


def reset(slug: str, *, oracle: list[str], version: int) -> dict:
    """A fresh milestone (distill) starts every decision as pending."""
    text = milestone_text(slug) or ""
    state = dict(version=version, oracle=oracle, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                 decisions={d.id: dict(status="pending", attempts=0) for d in parse_milestone_dag(text)},
                 gates={}, branch=None, frozen_m0=None)
    save(slug, state)
    return state


def sync(slug: str, state: dict) -> dict:
    """Add decisions a patch introduced; drop ones it removed (their history stays in the trajectory)."""
    text = milestone_text(slug) or ""
    ids = [d.id for d in parse_milestone_dag(text)]
    dec = state.setdefault("decisions", {})
    for did in ids:
        dec.setdefault(did, dict(status="pending", attempts=0))
    for did in [k for k in dec if k not in ids]:
        dec.pop(did)
    return state


def ready(slug: str, state: dict | None = None) -> list[str]:
    """Pending decisions whose dependencies are done, in milestone then file order; ⊗ companions
    of a ready decision are listed with it (they must land in the same candidate)."""
    text = milestone_text(slug)
    if not text:
        return []
    state = state or load(slug)
    status = {k: v["status"] for k, v in state.get("decisions", {}).items()}
    dag = parse_milestone_dag(text)
    order = {d.id: i for i, d in enumerate(dag)}
    ok = [d for d in dag if status.get(d.id) != "done" and all(status.get(u) == "done" for u in d.depends_on if u in order)]
    if not ok:
        return []
    first_phase = min(int(d.id[1:].split(".")[0]) for d in ok)
    head = [d for d in ok if int(d.id[1:].split(".")[0]) == first_phase]
    out = [head[0].id] + sorted(c for c in head[0].companions if status.get(c) != "done")
    return list(dict.fromkeys(out))


def context(slug: str) -> str | None:
    """Prompt block for the student: the next decision row(s), verbatim, plus progress and the freeze."""
    text = milestone_text(slug)
    if not text:
        return None
    state = sync(slug, load(slug))
    blocks = decision_blocks(text)
    nxt = ready(slug, state)
    done = [k for k, v in state["decisions"].items() if v["status"] == "done"]
    target = parse_target_ms(text)
    lines = [f"## 里程碑模式（ForgeKernel 架构优先课程；problems/{slug}/milestone.md v{state.get('version', '?')}）",
             f"已完成 {len(done)}/{len(state['decisions'])} 个决策：{', '.join(done) or '无'}。"
             + (f" 目标 target_ms = {target}。" if target else "")]
    if nxt:
        lines.append(f"本轮实现 **{' ⊗ '.join(nxt)}**（同一个候选里一起落地），只做这一行，不要提前做后面的决策。"
                     f"round_report 里写 `milestone_decision: {', '.join(nxt)}`。")
        for did in nxt:
            lines.append(f"### {did}\n{blocks.get(did, '(决策文本缺失)')}")
        g = gates(text).get(phase(nxt[0]))
        if g:
            lines.append(f"该阶段的 Gate（全部决策完成后由驱动核对端到端时间）：\n{g['text']}")
    else:
        lines.append("里程碑的决策已全部完成。若仍未达到目标，本轮先按 insights 继续优化；驱动会请 teacher 诊断并修订里程碑。")
    if state.get("branch"):
        lines.append(f"工作区载入的是里程碑分支 {state['branch']}（正确但尚未快过当前最优）。在它上面继续，而不是从头写。")
    if state.get("frozen_m0"):
        lines.append("M0 已通过 Gate 并冻结：不要改 tile / CTA 线程数 / warp 角色 / pipeline 结构 / 算法划分；"
                     "这些改动会在上 GPU 前被拒。若测量表明只有换结构才能突破，在 round_report 的 conclusion_if_loss 里写明，"
                     "teacher 会修订 M0。")
    lines.append("里程碑给的是决策和参数，不是代码；硬件接口怎么写，查 vendor/forgekernel/hw_kb/cutedsl/sm90/（H100 认证，H20 未复核）。")
    return "\n".join(lines)


def check_frozen(slug: str, schedule) -> str | None:
    """Reason to reject a candidate that changes the frozen M0 architecture, else None."""
    state = load(slug)
    frozen = state.get("frozen_m0")
    if not frozen or not schedule:
        return None
    from harness.promote import decisions
    now = decisions(schedule)
    changed = {k: [frozen.get(k), now.get(k)] for k in set(frozen) | set(now)
               if (k in M0_KEYS or k.startswith("pipeline.")) and frozen.get(k) != now.get(k)}
    if not changed:
        return None
    return ("M0 frozen after its gate passed; this candidate changes " +
            ", ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in sorted(changed.items())) +
            ". Ask the teacher to revise M0 (python -m harness.forge diagnose --problem ...).")


def record(slug: str, rec: dict, candidate: Path, schedule) -> dict | None:
    """Update progress after a measured round. Returns what changed (for the round record)."""
    text = milestone_text(slug)
    if not text:
        return None
    state = sync(slug, load(slug))
    named = [d.strip() for d in re.split(r"[,\s⊗]+", str(rec.get("decision_id") or "")) if d.strip()]
    named = [d for d in named if d in state["decisions"]]
    correct = str(rec.get("status") or "").upper() == "ACCEPTED" and rec.get("decision") in ("keep", "discard")
    out = dict(decisions=named, correct=correct)
    state["rounds_since_teacher"] = state.get("rounds_since_teacher", 0) + 1
    for did in named:
        d = state["decisions"][did]
        d["attempts"] = d.get("attempts", 0) + 1
        d["last"] = dict(ts=rec.get("ts"), decision=rec.get("decision"), status=rec.get("status"))
        if correct:
            d.update(status="done", ts=rec.get("ts"), total_us=rec.get("total_us"))
    if rec.get("decision") == "keep":
        state["branch"] = None
    elif correct and named:
        state["branch"] = str(candidate.relative_to(REPO))
        out["branch"] = state["branch"]
    # gates: every decision of the phase done -> check the end-to-end line
    for ph, g in gates(text).items():
        ids = [k for k in state["decisions"] if phase(k) == ph]
        if not ids or any(state["decisions"][k]["status"] != "done" for k in ids) or ph in state["gates"]:
            continue
        total = rec.get("total_us") if correct else None
        if total is None or g["threshold_us"] is None:
            verdict = "UNPRICED" if g["threshold_us"] is None else "PENDING"
        else:
            verdict = "PASS" if total <= g["threshold_us"] else "FAIL"
        if verdict == "PENDING":
            continue
        state["gates"][ph] = dict(perf=verdict, measured_us=total, threshold_us=g["threshold_us"],
                                  mechanism="UNVERIFIED", ts=rec.get("ts"))
        out.setdefault("gates", {})[ph] = verdict
        if ph == "M0" and verdict in ("PASS", "UNPRICED") and schedule:
            from harness.promote import decisions
            state["frozen_m0"] = {k: v for k, v in decisions(schedule).items()
                                  if k in M0_KEYS or k.startswith("pipeline.")}
            out["frozen_m0"] = True
    save(slug, state)
    return out


def needs_teacher(slug: str, *, no_gain_rounds: int, plateau: int, best_us: float | None) -> str | None:
    """ForgeKernel re-enters the arch agent at an exhausted decision graph or a plateau."""
    text = milestone_text(slug)
    if not text:
        return None
    state = load(slug)
    target = parse_target_ms(text)
    if not ready(slug, state) and (target is None or best_us is None or best_us > target * 1000):
        return "decision graph exhausted below target"
    since = state.get("rounds_since_teacher", 0)
    if no_gain_rounds >= plateau and since >= plateau:
        return f"{no_gain_rounds} rounds without a new best"
    return None
