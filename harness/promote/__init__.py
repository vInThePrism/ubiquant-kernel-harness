"""Reference generations (ForgeKernel-style "promote / seal").

A kept candidate that beats the current reference by more than the noise floor becomes the next
generation: archive/references/<slug>/g<k>/ holds the kernel and reference.json with

* measured totals and per-case times (with backend and measurement scope);
* the architecture decisions read from its schedule (tile, CTA, roles, pipelines, smem/CTA bounds);
* validated decisions: what changed versus the previous generation, with the measured per-case
  effect and the cases where it helped or hurt (its applicability conditions). Only changes that
  were measured together are recorded; a generation with several simultaneous changes says so;
* hardware evidence from the same candidate (ptxas resources, profiler bottleneck classes).

The next run starts from this reference and must beat it; its architecture decisions remain open
to revision when measurements show a limit only a new structure can lift.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil

NOISE_FLOOR = 0.015


def root(repo: Path, slug: str) -> Path:
    return repo / "archive" / "references" / slug


def chain(repo: Path, slug: str) -> list[dict]:
    p = root(repo, slug) / "chain.json"
    return json.loads(p.read_text()) if p.is_file() else []


def _cases(rec) -> dict:
    out = {}
    for c in (rec.get("local_cases") or []) + (rec.get("cases") or []):
        name, us = c.get("name") or c.get("case"), c.get("median_us") or c.get("runtime_us")
        if name and isinstance(us, (int, float)) and us > 0:
            out.setdefault(name, float(us))
    return out


def decisions(schedule) -> dict:
    """Architecture decisions a schedule fixes (the 'M0' layer: partition, roles, pipeline, budget)."""
    if not schedule:
        return {}
    from harness.schedule import residency
    plan = schedule["plan"]
    out = {"algorithm.family": plan["algorithm"]["family"], "algorithm.partition": plan["algorithm"]["partition"],
           "tile": plan["tile"], "block": plan["block"],
           "roles": schedule.get("roles") or plan["roles"]}
    for name, p in (schedule.get("pipelines") or {}).items():
        out[f"pipeline.{name}"] = {k: p[k] for k in ("stages", "copy", "producer", "consumer", "bytes_per_stage")}
    res = residency(schedule)
    out["smem_bytes"], out["ctas_bound"] = res["smem_bytes"], res["ctas_bound"]
    if schedule.get("ctas_per_sm"):
        out["ctas_per_sm"] = schedule["ctas_per_sm"]
    return out


def hardware(evidence_path: Path | None) -> dict:
    if not evidence_path or not evidence_path.is_file():
        return {}
    fb = json.loads(evidence_path.read_text()).get("feedback", {})
    out = {}
    funcs = (fb.get("compiler") or {}).get("functions") or {}
    if funcs:
        out["ptxas"] = {k[:80]: {x: v.get(x) for x in ("registers", "spill_store_bytes", "spill_load_bytes", "static_smem_bytes")
                                 if x in v} for k, v in list(funcs.items())[:4]}
    launches = (fb.get("profile") or {}).get("launches") or []
    keep = ("gpu__time_duration.sum", "sm__warps_active.avg.pct_of_peak_sustained_active",
            "launch__occupancy_limit_shared_mem", "launch__registers_per_thread",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed", "sm__throughput.avg.pct_of_peak_sustained_elapsed")
    if launches:
        out["profile"] = [dict(kernel=l["kernel"][:80], bottleneck=l.get("class"),
                               metrics={k: l["metrics"][k] for k in keep if k in l.get("metrics", {})}) for l in launches[:3]]
    if fb.get("roofline"):
        out["roofline_case_pct_sol"] = {r["case"]: r.get("pct_sol") for r in fb["roofline"].get("cases", []) if "pct_sol" in r}
    return out


def _delta(a, b):
    return {k: [a.get(k), b.get(k)] for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)}


def promote(repo: Path, cfg, rec: dict, candidate: Path, schedule, *, noise: float = NOISE_FLOOR) -> dict:
    """Make `candidate` the next reference generation if it beats the last one by > noise."""
    gens = chain(repo, cfg.slug)
    total = rec.get("total_us")
    if not isinstance(total, (int, float)) or total <= 0 or not candidate.is_file():
        return {"promoted": False, "reason": "no verified total time"}
    same = [g for g in gens if g.get("scope") == rec.get("scope")]
    prev = same[-1] if same else None
    if prev and total > prev["total_us"] * (1 - noise):
        return {"promoted": False, "reason": f"within {noise:.1%} of g{prev['generation']}",
                "reference": prev["generation"]}
    k = len(gens)
    dest = root(repo, cfg.slug) / f"g{k}"
    dest.mkdir(parents=True, exist_ok=True)
    kernel = dest / ("kernel" + candidate.suffix)
    shutil.copyfile(candidate, kernel)
    cases = _cases(rec)
    meta = dict(generation=k, slug=cfg.slug, lang=cfg.lang, ts=rec.get("ts"), sha=rec.get("candidate_sha"),
                scope=rec.get("scope"), backend=rec.get("backend"), contest=getattr(cfg, "contest", None),
                total_us=total, cases=cases, kernel=str(kernel.relative_to(repo)),
                parent_generation=prev["generation"] if prev else None,
                change_class=rec.get("change_class"), hypothesis=rec.get("hypothesis"),
                claimed_mechanism=rec.get("mechanism"),   # agent's explanation: a claim, not certified
                decisions=decisions(schedule), hardware=hardware(repo / rec["evidence"] if rec.get("evidence") else None))
    if prev:
        before = dict(prev.get("cases", {}))
        per_case = {c: round(100 * (us - before[c]) / before[c], 2) for c, us in cases.items() if before.get(c)}
        changed = _delta(prev.get("decisions", {}), meta["decisions"])
        meta["validated"] = dict(
            vs_generation=prev["generation"],
            total_pct=round(100 * (total - prev["total_us"]) / prev["total_us"], 2),
            per_case_pct=per_case,
            helped=[c for c, d in per_case.items() if d <= -1.5],
            hurt=[c for c, d in per_case.items() if d >= 1.5],
            decision_changes=changed,
            attribution=("single schedule change" if len(changed) == 1 else
                         "code-level change (schedule unchanged)" if not changed else
                         f"{len(changed)} schedule fields changed together: effect is joint, not per field"))
    (dest / "reference.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    gens.append({k2: meta[k2] for k2 in ("generation", "ts", "sha", "scope", "backend", "total_us", "kernel")}
                | {"cases": cases, "decisions": meta["decisions"]})
    (root(repo, cfg.slug) / "chain.json").write_text(json.dumps(gens, ensure_ascii=False, indent=1))
    return {"promoted": True, "generation": k, "path": str(dest.relative_to(repo))}


def context(repo: Path, slug: str, budget_chars: int = 3000) -> str:
    """Prompt block: current reference, validated decisions of past generations, and the target."""
    gens = chain(repo, slug)
    if not gens:
        return ""
    cur = json.loads((root(repo, slug) / f"g{gens[-1]['generation']}" / "reference.json").read_text())
    lines = [f"## 参考代际（第 {cur['generation']} 代；共 {len(gens)} 代）",
             f"当前参考：{cur.get('kernel')}，{cur.get('total_us') or 0:.1f} μs（{cur.get('backend')}）。下一代需要快过它 {NOISE_FLOOR:.1%} 以上才会成为新参考。",
             "当前架构决策：" + json.dumps(cur.get("decisions", {}), ensure_ascii=False)]
    if cur.get("hardware"):
        lines.append("该参考的硬件证据：" + json.dumps(cur["hardware"], ensure_ascii=False)[:900])
    lines.append("历代已验证的决策（实测效果；helped/hurt 即适用条件）：")
    for g in reversed(gens[1:]):
        ref = json.loads((root(repo, slug) / f"g{g['generation']}" / "reference.json").read_text())
        v = ref.get("validated", {})
        pct = v.get("total_pct")
        pct = f"{pct:+.1f}%" if isinstance(pct, (int, float)) else "n/a"
        lines.append(f"- g{v.get('vs_generation')}→g{ref.get('generation')} {pct} [{v.get('attribution')}] "
                     f"{json.dumps(v.get('decision_changes'), ensure_ascii=False)[:300]} "
                     f"helped={v.get('helped')} hurt={v.get('hurt')} | {str(ref.get('hypothesis'))[:120]}")
    lines.append("架构决策可以推翻：若测量显示瓶颈来自结构本身（例如 occupancy 被 smem 限制、grid 填不满 SM），"
                 "可以改 tile/角色/stage，而不只在现有结构内调参。")
    text = "\n".join(lines)
    return text if len(text) <= budget_chars else text[:budget_chars] + "\n…(更早的代际见 archive/references/" + slug + "/)"
