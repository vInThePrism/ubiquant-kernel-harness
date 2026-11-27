"""把 archive/rounds.jsonl 压成 ~25 行的历史摘要（纯脚本，零 token），给反思与编码轮使用。"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


def load_rounds(path: Path, slug: str) -> list[dict]:
    if not path.exists():
        return []
    return [r for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip()) if r.get("slug") == slug]


def _cases(r: dict) -> dict[str, float]:
    return {c.get("name") or c.get("case"): (c.get("median_us") or c.get("runtime_us"))
            for c in (r.get("cases") or []) if (c.get("median_us") or c.get("runtime_us"))}


def _infra(r: dict) -> bool:
    """SSH/GPU 不可达的轮次与候选无关，不进摘要（否则 agent 读到的是网络噪声）。"""
    if r.get("decision") == "infra" or r.get("status") == "InfraError":
        return True
    reason = str(r.get("reason") or "").lower()
    return r.get("status") == "DriverError" and r.get("backend") == "local" and any(
        m in reason for m in ("broken pipe", "permission denied", "timed out", "connection", "mux_client"))


def digest(rounds: list[dict], last_n: int = 8) -> str:
    rounds = [r for r in rounds if not _infra(r)]
    if not rounds:
        return "（尚无历史）"
    lines, best, best_cases = [], None, {}
    cls_stats: dict[str, list[float]] = defaultdict(list)
    cls_keep: Counter = Counter()
    fails: Counter = Counter()
    pred_err: list[float] = []
    case_moves: list[str] = []
    no_gain = 0
    for i, r in enumerate(rounds):
        t, cls = r.get("total_us"), r.get("change_class") or "unknown"
        if r["decision"] == "invalid":
            fails[(r.get("reason") or r.get("status") or "invalid")[:60]] += 1
        if i >= len(rounds) - last_n:
            ref = r.get("ts", "seed")
            lines.append(f"r{i} {ref} {r.get('backend') or '?'} {r['decision']} "
                         f"{str(r.get('hypothesis') or '')[:100]} | 预测 {r.get('predicted_total_us') or '?'} "
                         f"实测 {t or '?'} μs | {str(r.get('reason') or '')[:120]}")
            if r.get("falsifier"):
                lines.append(f"  目标 {r.get('target_case', '?')} | 反证 {r['falsifier'][:120]}")
            if r.get("feedback") and i >= len(rounds) - 2:
                lines.append(r["feedback"][:2200])
            if r.get("evidence"):
                lines.append(f"  原始观测 {r['evidence']}")
        if r.get("screen_decision"):
            no_gain += 1
            continue
        if r["decision"] == "invalid":
            no_gain += 1
            continue
        if t and best and cls != "baseline":
            cls_stats[cls].append(100.0 * (t - best) / best)
        if t and r.get("predicted_total_us"):
            try:
                pred_err.append(100.0 * (float(r["predicted_total_us"]) - t) / t)
            except ValueError:
                pass
        if i >= len(rounds) - last_n and t and best_cases:
            cs = _cases(r)
            moves = [f"{k}:{100*(v-best_cases[k])/best_cases[k]:+.0f}%" for k, v in cs.items() if k in best_cases]
            if moves:
                case_moves.append(f"  r{i} [{r['decision']}] {cls}: " + " ".join(moves))
        if r["decision"] == "keep":
            best, best_cases, no_gain = t, _cases(r) or best_cases, 0
            cls_keep[cls] += 1
        else:
            no_gain += 1
    keeps = [(i, r) for i, r in enumerate(rounds) if r["decision"] == "keep"]
    lines.append(f"共 {len(rounds)} 轮；保留 {len(keeps)}；当前最优 {best:.1f} μs；已连续 {no_gain} 轮无提升" if best
                 else f"共 {len(rounds)} 轮；尚无有效成绩")
    lines.append("最优轨迹（最近 5 次保留）：")
    lines += [f"  r{i} {r['total_us']:.1f} μs  [{r.get('change_class','?')}] {r.get('hypothesis','')[:90]}" for i, r in keeps[-5:]]
    lines.append("各类改动（相对当时最优的耗时变化，负=更快）：")
    for c, ds in sorted(cls_stats.items(), key=lambda kv: min(kv[1]))[:8]:
        lines.append(f"  {c}: 试 {len(ds)} 次，保留 {cls_keep[c]}，最好 {min(ds):+.1f}%，中位 {sorted(ds)[len(ds)//2]:+.1f}%")
    if best_cases:
        slowest = sorted(best_cases.items(), key=lambda item: -item[1])[:4]
        lines.append("父版本主要耗时：" + " ".join(f"{name}={us:.1f}μs" for name, us in slowest))
    if case_moves:
        lines.append("最近几轮各用例相对当时最优的变化：")
        lines += case_moves[-last_n:]
    if fails:
        lines.append("失败原因：" + "；".join(f"{k}×{v}" for k, v in fails.most_common(4)))
    if pred_err:
        bias = sum(pred_err) / len(pred_err)
        lines.append(f"预测偏差：{len(pred_err)} 次，平均 {bias:+.0f}%（正=预测比实际慢；负=过于乐观）")
    return "\n".join(lines)


def case_champions(rounds: list[dict], margin: float = 0.03) -> list[dict]:
    """逐形状冠军（纯脚本）：每个用例上最快的正确版本，若明显快于当前最优在该用例上的耗时则列出。

    思路来源：CompoundingKernel（保留全部正确版本，慢版本可能是更快版本的祖先）与
    质量-多样性搜索（MAP-Elites/islands）。在本比赛里最直接的利用方式是"按形状分派"合并：
    总时间输了、但在某些形状上赢了的候选，是当前最优缺失的局部最优解。
    只与当前最优同一后端（local/platform）的测量比较，避免混用不同计时口径。
    """
    best = None
    for r in rounds:
        if r.get("change_class") == "baseline" or r.get("decision") == "keep":
            best = r if r.get("decision") == "keep" and _cases(r) else None
    if best is None:
        return []
    base, backend = _cases(best), best.get("backend")
    champs: dict[str, dict] = {}
    for r in rounds:
        if r.get("decision") == "invalid" or r.get("change_class") == "baseline" or r is best or str(r.get("status")).upper() != "ACCEPTED" or r.get("backend") != backend or not r.get("ts"):
            continue
        for name, us in _cases(r).items():
            ref = base.get(name)
            if ref and us < ref * (1 - margin) and us < champs.get(name, {}).get("us", float("inf")):
                champs[name] = {"case": name, "us": us, "best_us": ref, "gain_pct": 100.0 * (ref - us) / ref,
                                "ts": r["ts"], "change_class": r.get("change_class", "?"),
                                "hypothesis": (r.get("hypothesis") or "")[:80]}
    return sorted(champs.values(), key=lambda c: -c["gain_pct"])


def champions_text(champs: list[dict], suffix: str, slug: str) -> str:
    if not champs:
        return "（暂无：没有候选在任何形状上明显快于当前最优）"
    lines = ["这些候选总时间没赢，但在以下形状上明显更快。可考虑按形状分派合并（不同形状走不同 kernel/配置）："]
    for c in champs:
        lines.append(f"- {c['case']}: {c['us']:.1f} μs vs 当前最优 {c['best_us']:.1f} μs（快 {c['gain_pct']:.0f}%）"
                     f" ← `archive/candidates/{slug}/{c['ts']}{suffix}` [{c['change_class']}] {c['hypothesis']}")
    return "\n".join(lines)
