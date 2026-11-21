"""SOL（Speed-of-Light）计算：没有 ncu 时，用"每用例耗时 + 题目公式 + H20 规格"判断瓶颈与上限。

对每个用例：
  t_mem  = 最少字节 / 峰值带宽
  t_comp = FLOPs / 峰值算力（按 compute_dtype）
  t_sol  = max(t_mem, t_comp)        理论最短时间
  bound  = memory / compute          由 t_mem 与 t_comp 谁大决定
若给出实测耗时 R：实际带宽、实际算力、%SOL = t_sol / R。

分数上限（两种计分口径都给）：
  total：base × min(1.5, T_std / Σ t_sol)              练习赛页面写的口径
  per_case：base/n × Σ min(1.5, B_j / t_sol_j)          赛制文档写的口径（需每用例标程时间）
"""
from __future__ import annotations

from typing import Any

from .problems import ProblemDef, match_case
from .specs import GPUSpec


def case_sol(case, spec: GPUSpec, compute_dtype: str) -> dict[str, float]:
    t_mem = case.min_bytes / (spec.dram_bw_tbs * 1e12)
    t_comp = case.flops / (spec.peak(compute_dtype) * 1e12)
    return {"t_mem_us": t_mem * 1e6, "t_comp_us": t_comp * 1e6,
            "t_sol_us": max(t_mem, t_comp) * 1e6,
            "bound": "memory" if t_mem >= t_comp else "compute"}


def analyze(pdef: ProblemDef, spec: GPUSpec, runtimes_us: dict[str, float] | None = None,
            compute_dtype: str | None = None, base: float = 1000.0,
            t_std_us: float | None = None, baseline_us: dict[str, float] | None = None) -> dict[str, Any]:
    dt = compute_dtype or pdef.compute_dtype
    rows = []
    unmatched = []
    for c in pdef.cases:
        r = case_sol(c, spec, dt)
        r.update({"case": c.name, "flops": c.flops, "min_bytes": c.min_bytes})
        rows.append(r)
    if runtimes_us:
        by_name = {r["case"]: r for r in rows}
        for name, us in runtimes_us.items():
            c = match_case(pdef, name)
            if c is None:
                unmatched.append(name)
                continue
            r = by_name[c.name]
            r["runtime_us"] = us
            r["achieved_tbs"] = c.min_bytes / (us * 1e-6) / 1e12
            r["achieved_tflops"] = c.flops / (us * 1e-6) / 1e12
            r["pct_sol"] = 100.0 * r["t_sol_us"] / us
            r["pct_peak_bw"] = 100.0 * r["achieved_tbs"] / spec.dram_bw_tbs
            r["pct_peak_compute"] = 100.0 * r["achieved_tflops"] / spec.peak(dt)

    sol_total = sum(r["t_sol_us"] for r in rows)
    out: dict[str, Any] = {
        "problem": pdef.slug, "gpu": spec.name, "compute_dtype": dt,
        "provisional_fields": list(spec.provisional), "cases": rows,
        "sol_total_us": sol_total, "unmatched_cases": unmatched,
    }
    if all("runtime_us" in r for r in rows) and rows:
        tot = sum(r["runtime_us"] for r in rows)
        out["runtime_total_us"] = tot
        out["pct_sol_total"] = 100.0 * sol_total / tot
    if t_std_us:
        out["t_std_us"] = t_std_us
        out["score_ceiling_total"] = round(base * min(1.5, t_std_us / sol_total), 4)
        if "runtime_total_us" in out:
            out["score_now_total"] = round(base * min(1.5, t_std_us / out["runtime_total_us"]), 4)
    if baseline_us:
        n = len(rows)
        acc = 0.0
        for r in rows:
            c = match_case(pdef, r["case"])
            bj = next((v for k, v in baseline_us.items() if match_case(pdef, k) is c), None)
            if bj is None:
                acc = None
                break
            acc += min(1.5, bj / r["t_sol_us"])
        if acc is not None:
            out["score_ceiling_per_case"] = round(base / n * acc, 4)
    return out


def format_table(res: dict[str, Any]) -> str:
    lines = [f"{res['problem']} on {res['gpu']} (compute={res['compute_dtype']}"
             + (", 峰值算力为暂定值" if "peak_tflops" in res["provisional_fields"] else "") + ")"]
    hdr = f"{'case':28} {'bound':8} {'t_sol_us':>9} {'run_us':>9} {'%SOL':>6} {'TB/s':>6} {'TFLOPS':>7}"
    lines.append(hdr)
    for r in res["cases"]:
        lines.append(f"{r['case'][:28]:28} {r['bound']:8} {r['t_sol_us']:9.2f} "
                     f"{r.get('runtime_us', float('nan')):9.2f} {r.get('pct_sol', float('nan')):6.1f} "
                     f"{r.get('achieved_tbs', float('nan')):6.2f} {r.get('achieved_tflops', float('nan')):7.2f}")
    lines.append(f"Σ t_sol = {res['sol_total_us']:.2f} us"
                 + (f"; Σ runtime = {res['runtime_total_us']:.2f} us; %SOL = {res['pct_sol_total']:.1f}%"
                    if "runtime_total_us" in res else ""))
    if "score_ceiling_total" in res:
        lines.append(f"T_std = {res['t_std_us']:.2f} us → 分数上限(总时间口径) = {res['score_ceiling_total']}"
                     + (f"; 当前 = {res['score_now_total']}" if "score_now_total" in res else ""))
    if res["unmatched_cases"]:
        lines.append(f"未匹配的用例名：{res['unmatched_cases']}")
    return "\n".join(lines)
