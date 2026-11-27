"""ncu → 一个用例的硬件指纹、确定性诊断、处方、以及“诊断对不对”的复盘（纯函数，零 token）。

设计依据（公开的 kernel agent 实践）：
- 指标少而准：每类瓶颈只给 3–4 个关键指标（CudaForge：24 个指标子集优于全量，评审每轮只盯 3–4 个）。
- 诊断交给确定性程序（TIRx：agent 把预算花在弄清“为什么慢”就没预算探索）。
- 处方必须回指一个指标（KernelAgent 的 recommended_fixes 每条都带 rationale）。
- 改完核对预测的指标有没有按预期变（KernelAgent 的 was_diagnosis_correct / was_fix_effective）。

访存受限 kernel 的第一性原理：耗时 ≈ 搬的字节 ÷ 实际带宽。所以按顺序问：
  ① 多搬了吗（实际 DRAM 字节 ÷ 理论最少字节）  ② 搬得够快吗（DRAM 吞吐占峰值）
  ③ 不够快是因为并行度（波数、负载不均）、资源（占用率被寄存器/共享内存卡住）还是延迟（在途数据不够）
  ④ 已经跑满 → 只剩 L2 驻留、合并 kernel。
"""
from __future__ import annotations

import math
import os
import re

STALL = "smsp__warp_issue_stalled_{}_per_warp_active.pct"
DRAM_PCT = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
MEM_PCT = "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
SM_PCT = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
OCC = "sm__warps_active.avg.pct_of_peak_sustained_active"
TIME = "gpu__time_duration.sum"
L2_BYTES = 60 * 2 ** 20       # H20 L2 60 MiB（CLAUDE.md）


def target_sms() -> int:
    return int(os.getenv("HARNESS_TARGET_SMS", "78"))


def _f(x):
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


# ---------------------------------------------------------------- 指纹

def fingerprint(profile: dict, case: dict | None = None) -> dict | None:
    """把一次 profile（一个用例的若干 launch）聚合成一个指纹：总量按和，比例按耗时加权。"""
    launches = [l for l in (profile or {}).get("launches", []) if _f(l.get("metrics", {}).get(TIME))]
    if not launches:
        return None
    total = sum(l["metrics"][TIME] for l in launches) or 1.0

    def wavg(key):
        vals = [(l["metrics"][key], l["metrics"][TIME]) for l in launches if _f(l["metrics"].get(key)) is not None]
        weight = sum(w for _, w in vals)
        return sum(v * w for v, w in vals) / weight if weight else None

    def tsum(key):
        vals = [l["metrics"][key] for l in launches if _f(l["metrics"].get(key)) is not None]
        return sum(vals) if vals else None

    top = max(launches, key=lambda l: l["metrics"][TIME])
    m = top["metrics"]
    limits = [m.get(k) for k in ("launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem",
                                  "launch__occupancy_limit_blocks", "launch__occupancy_limit_warps")]
    limits = [v for v in limits if _f(v) and v > 0]
    resident = min(limits) if limits else None
    limiter = None
    if limits:
        names = {"launch__occupancy_limit_registers": "寄存器", "launch__occupancy_limit_shared_mem": "共享内存",
                 "launch__occupancy_limit_blocks": "block 数上限", "launch__occupancy_limit_warps": "warp 数上限"}
        limiter = min((k for k in names if _f(m.get(k)) and m[k] > 0), key=lambda k: m[k])
        limiter = names[limiter]
    grid = _f(m.get("launch__grid_size"))
    waves = grid / (target_sms() * resident) if grid and resident else None
    smax, savg = _f(m.get("sm__cycles_active.max")), _f(m.get("sm__cycles_active.avg"))
    dram_bytes = None
    if tsum("dram__bytes_read.sum") is not None or tsum("dram__bytes_write.sum") is not None:
        dram_bytes = (tsum("dram__bytes_read.sum") or 0) + (tsum("dram__bytes_write.sum") or 0)
    case = case or {}
    min_bytes = _f(case.get("min_bytes"))
    cold = [l.get("cold_us") for l in launches if _f(l.get("cold_us"))]
    fp = {
        "case": case.get("name"), "time_us": round(total, 3), "launches": len(launches),
        "kernel": str(top.get("kernel", ""))[:80],
        "dram_pct": wavg(DRAM_PCT), "mem_pct": wavg(MEM_PCT), "sm_pct": wavg(SM_PCT), "occ": wavg(OCC),
        "long_sb": wavg(STALL.format("long_scoreboard")), "barrier": wavg(STALL.format("barrier")),
        "lg_throttle": wavg(STALL.format("lg_throttle")), "mio": wavg(STALL.format("mio_throttle")),
        "l2_hit": wavg("lts__t_sector_hit_rate.pct"),
        "sector_ld": wavg("smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct"),
        "sector_st": wavg("smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct"),
        "smem_conflicts": tsum("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"),
        "local_ld": tsum("smsp__sass_inst_executed_op_local_ld.sum"),
        "regs": _f(m.get("launch__registers_per_thread")),
        "smem_kb": (m["launch__shared_mem_per_block_allocated"] / 1024) if _f(m.get("launch__shared_mem_per_block_allocated")) else None,
        "grid": grid, "block": _f(m.get("launch__block_size")), "resident": resident, "limiter": limiter,
        "waves": waves, "imbalance": (smax / savg) if smax and savg else None,
        "bytes_mb": dram_bytes / 1e6 if dram_bytes is not None else None,
        "min_mb": min_bytes / 1e6 if min_bytes else None,
        "overfetch": (dram_bytes / min_bytes) if dram_bytes is not None and min_bytes else None,
        # 能不能留在 L2 看输入量（输出可以流式写出，不必占 L2）
        "footprint_mb": (_f(case.get("in_bytes")) or min_bytes or 0) / 1e6 or None,
        "cold_us": sum(cold) if len(cold) == len(launches) else None,
    }
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in fp.items()}


# ---------------------------------------------------------------- 诊断与处方

# 处方库：id → (修法, 期望看到的指标变化)。id 稳定，复盘和“此用例不再试”都按 id 记。
PRESCRIPTIONS = {
    "P-spill": ("消除寄存器溢出：减少每线程同时活跃的数组/循环展开，或 __launch_bounds__ 放宽", "local_ld → 0"),
    "P-coalesce": ("让一个 warp 的访问落在连续地址上并用 128 位向量读写（float4），去掉跨步/标量访问", "sector_ld ↑ 到 ≥ 90%"),
    "P-onepass": ("把输入读两遍改成只读一遍：统计量（max/sum/平方和）和数据一起留在寄存器或共享内存里", "overfetch ↓ 到 ≈ 1.0"),
    "P-traffic": ("找出多余的 DRAM 流量（重复读、写了又读的中间结果、未用满的 sector）并去掉", "overfetch ↓"),
    "P-split": ("把工作拆得更细（更多 CTA，或一行拆给多个 warp/CTA），让 78 个 SM 都有活", "waves ↑ 到 ≥ 2 或整数波"),
    "P-tail": ("消除最后一波的尾巴：改成 persistent（grid = SM 数 × 驻留数）按块循环，或调块大小让波数接近整数", "imbalance ↓ 到 < 1.1"),
    "P-regs": ("压寄存器让每 SM 多驻留 CTA（__launch_bounds__(T, minBlocks)、缩短数组、少展开）", "occ ↑"),
    "P-smem": ("减少每 CTA 的共享内存（更少 stage / 更小 tile），让每 SM 多驻留 CTA", "occ ↑"),
    "P-ilp": ("每线程一次发出更多独立加载（循环展开、多行并行、更宽向量），增加在途字节", "long_sb ↓, dram_pct ↑"),
    "P-async": ("用 cp.async / TMA 提前预取下一块，让访存和计算重叠", "long_sb ↓, dram_pct ↑"),
    "P-l2": ("让输入留在 L2：读用 evict_last / 持久化，写输出用 .cs / evict_first 流式写，不挤占输入", "l2_hit ↑, cold_us − time_us ↑"),
    "P-fuse": ("合并 kernel / 减少启动次数和全局同步", "launches ↓"),
    "P-launch": ("小用例主要是启动和尾部延迟：减少 kernel 数、一个 CTA 多做几行、避免多余同步", "time_us ↓"),
}


def peak_dram_tbs() -> float:
    return float(os.getenv("HARNESS_DRAM_PEAK_TBS", "4.02"))


def diagnose(fp: dict | None, dead: set | None = None) -> dict | None:
    """确定性诊断：类别、一行结论、3–4 个关键指标、2–3 条处方（跳过本用例已证伪的处方）。"""
    if not fp:
        return None
    dead = dead or set()
    t, dram, occ, lsb = fp.get("time_us") or 0, fp.get("dram_pct"), fp.get("occ"), fp.get("long_sb")
    over, waves, imb = fp.get("overfetch"), fp.get("waves"), fp.get("imbalance")
    sector = fp.get("sector_ld")
    fixes: list[tuple[str, str]] = []   # (id, 依据)

    def add(pid, because):
        if pid not in dead and pid not in [f[0] for f in fixes]:
            fixes.append((pid, because))

    if fp.get("sm_pct") and dram is not None and fp["sm_pct"] > max(dram, fp.get("mem_pct") or 0) + 15 and fp["sm_pct"] >= 60:
        category, verdict = "compute", f"计算受限：SM 吞吐 {fp['sm_pct']:.0f}% 高于访存 {dram:.0f}%"
        add("P-ilp", f"sm_pct={fp['sm_pct']:.0f}%")
        focus = ["sm_pct", "dram_pct", "occ", "regs"]
    elif t and t < float(os.getenv("HARNESS_LAUNCH_BOUND_US", "8")):
        category, verdict = "launch", f"小用例（{t:.1f} μs）：主要是启动、首波填充和尾部延迟，不是带宽"
        add("P-launch", f"time_us={t:.1f}")
        if fp.get("launches", 1) > 1:
            add("P-fuse", f"launches={fp['launches']}")
        if waves is not None and waves < 1:
            add("P-split", f"waves={waves:.2f}")
        focus = ["time_us", "launches", "waves", "dram_pct"]
    elif fp.get("local_ld"):
        category, verdict = "resource", f"寄存器溢出：每次运行有 {fp['local_ld']:.0f} 条 local load"
        add("P-spill", f"local_ld={fp['local_ld']:.0f}")
        focus = ["local_ld", "regs", "occ", "dram_pct"]
    elif over is not None and over > 1.1:
        category = "traffic"
        verdict = f"多搬了：DRAM 实际 {fp['bytes_mb']:.1f} MB，理论最少 {fp['min_mb']:.1f} MB（{over:.2f}×）"
        if sector is not None and sector < 70:
            add("P-coalesce", f"sector_ld={sector:.0f}%")
        if over > 1.5:
            add("P-onepass", f"overfetch={over:.2f}×")
        add("P-traffic", f"overfetch={over:.2f}×")
        focus = ["overfetch", "sector_ld", "l2_hit", "dram_pct"]
    elif dram is not None and dram < float(os.getenv("HARNESS_DRAM_SAT_PCT", "85")):
        if (waves is not None and waves < 1) or (imb is not None and imb > 1.2):
            category = "parallelism"
            verdict = (f"没多搬，但只跑到峰值的 {dram:.0f}%：并行度不够"
                       + (f"（按 {target_sms()} SM 算波数 {waves:.2f}）" if waves is not None else "")
                       + (f"，SM 间负载不均 {imb:.2f}×" if imb else ""))
            if waves is not None and waves < 1:
                add("P-split", f"waves={waves:.2f}")
            add("P-tail", f"imbalance={imb:.2f}" if imb else f"waves={waves:.2f}")
            focus = ["dram_pct", "waves", "imbalance", "occ"]
        elif occ is not None and occ < 50 and fp.get("limiter") in ("寄存器", "共享内存"):
            category = "resource"
            verdict = f"没多搬，峰值只到 {dram:.0f}%：占用率 {occ:.0f}% 被{fp['limiter']}卡住，在途数据不够"
            add("P-regs" if fp["limiter"] == "寄存器" else "P-smem",
                f"occ={occ:.0f}%, 受限于{fp['limiter']}（regs={fp.get('regs')}, smem={fp.get('smem_kb')} KB）")
            add("P-ilp", f"long_sb={lsb:.0f}%" if lsb is not None else f"occ={occ:.0f}%")
            focus = ["dram_pct", "occ", "regs", "long_sb"]
        else:
            category = "latency"
            verdict = (f"没多搬，峰值只到 {dram:.0f}%：每 SM 在途数据不够，warp 在等全局内存"
                       + (f"（long scoreboard {lsb:.0f}%）" if lsb is not None else ""))
            add("P-ilp", f"long_sb={lsb:.0f}%" if lsb is not None else f"dram_pct={dram:.0f}%")
            add("P-async", f"dram_pct={dram:.0f}%")
            if occ is not None and occ < 50:
                add("P-regs", f"occ={occ:.0f}%")
            focus = ["dram_pct", "long_sb", "occ", "waves"]
    elif dram is not None:
        category = "at_limit"
        verdict = f"已跑满显存：峰值 {dram:.0f}%、几乎没多搬，剩下只有 L2 驻留和合并 kernel"
        if fp.get("footprint_mb") and fp["footprint_mb"] * 1e6 <= L2_BYTES * 0.9:
            add("P-l2", f"footprint={fp['footprint_mb']:.0f} MB ≤ L2")
        add("P-fuse", f"dram_pct={dram:.0f}%")
        focus = ["dram_pct", "overfetch", "l2_hit", "cold_us"]
    else:
        return {"category": "unknown", "verdict": "ncu 缺关键指标（DRAM 吞吐），无法判断", "focus": {}, "prescriptions": []}

    if fp.get("cold_us") and t and fp["cold_us"] > 1.1 * t and "cold_us" not in focus:
        focus = focus[:3] + ["cold_us"]
    prescriptions = [{"id": pid, "fix": PRESCRIPTIONS[pid][0], "because": because, "expect": PRESCRIPTIONS[pid][1]}
                     for pid, because in fixes[:3]]
    return {"category": category, "verdict": verdict,
            "focus": {k: fp.get(k) for k in focus if fp.get(k) is not None}, "prescriptions": prescriptions}


def agreement(diag: dict | None, rules: list[dict]) -> str | None:
    """两路诊断（我们的判断流程 vs ncu 自带规则）是否指向同一类瓶颈。"""
    if not diag or not rules:
        return None
    cats = [r.get("category") for r in rules[:2]]
    near = {"latency": {"latency", "resource", "parallelism"}, "resource": {"resource", "latency"},
            "parallelism": {"parallelism", "latency"}, "traffic": {"traffic"}, "at_limit": {"at_limit", "traffic"},
            "launch": {"parallelism", "latency"}, "compute": {"compute"}}
    return "一致" if any(c in near.get(diag["category"], {diag["category"]}) for c in cats) else "不一致"


# ---------------------------------------------------------------- 渲染

LABEL = {"time_us": ("耗时", "{:.1f} μs"), "dram_pct": ("DRAM 吞吐", "{:.0f}% 峰值"), "occ": ("占用率", "{:.0f}%"),
         "long_sb": ("等全局内存(long scoreboard)", "{:.0f}%"), "waves": ("波数(按 78 SM)", "{:.2f}"),
         "imbalance": ("SM 负载最大/平均", "{:.2f}×"), "overfetch": ("多搬比例", "{:.2f}×"),
         "sector_ld": ("读 sector 利用率", "{:.0f}%"), "l2_hit": ("L2 命中", "{:.0f}%"), "regs": ("寄存器/线程", "{:.0f}"),
         "local_ld": ("local load 条数", "{:.0f}"), "sm_pct": ("SM 吞吐", "{:.0f}%"), "launches": ("kernel 数", "{}"),
         "cold_us": ("冷 L2 耗时", "{:.1f} μs"), "smem_kb": ("共享内存/CTA", "{:.0f} KB")}


def fmt_metric(key, value) -> str:
    name, pattern = LABEL.get(key, (key, "{}"))
    try:
        return f"{name} {pattern.format(value)}"
    except (ValueError, TypeError):
        return f"{name} {value}"


def render(diag: dict | None, fp: dict | None = None, rules: list[dict] | None = None,
           hotspots: list[dict] | None = None, brief: bool = False) -> str:
    """≤ ~600 token 的诊断块。brief=True（换写法轮）只给类别、结论和关键指标，不给调参细节。"""
    if not diag:
        return ""
    head = f"ncu 诊断 {fp.get('case') if fp else ''}：[{diag['category']}] {diag['verdict']}"
    lines = [head, "  关键指标：" + "，".join(fmt_metric(k, v) for k, v in diag["focus"].items())]
    if fp and fp.get("cold_us") and fp.get("time_us"):
        lines.append(f"  L2 冷/热：清空 L2 后 {fp['cold_us']:.1f} μs vs 不清 {fp['time_us']:.1f} μs"
                     f"（差 {fp['cold_us'] - fp['time_us']:.1f} μs，是“让数据留在 L2”的上限）")
    if brief:
        return "\n".join(lines)
    if rules:
        tag = agreement(diag, rules)
        lines.append("  ncu 自带规则（预计加速）" + (f"，与上面的判断{tag}" if tag else "") + "：")
        for r in rules[:3]:
            sp = f"{r['speedup']:.0f}%" if r.get("speedup") is not None else "?"
            lines.append(f"    - [{sp}] {r['text'][:180]}")
    if hotspots:
        lines.append("  warp 卡得最多的源码行：")
        for h in hotspots[:3]:
            lines.append(f"    - 第 {h['line']} 行（{h['share']:.0f}% stall 采样）：{h['source'][:90]}")
    if diag["prescriptions"]:
        lines.append("  候选处方（选一个实现，报告写 prescription: 和 predicted_metrics:）：")
        for p in diag["prescriptions"]:
            lines.append(f"    - {p['id']}：{p['fix']}。依据 {p['because']}；预期 {p['expect']}")
    return "\n".join(lines)


def brief_text(text: str) -> str:
    """把完整诊断块缩成换写法轮用的简版（CuTeGen：结构未定时细粒度调参指标只会诱导短视调参）。"""
    keep, skip = [], False
    for line in (text or "").splitlines():
        if line.startswith("  ncu 自带规则") or line.startswith("  warp 卡得最多") or line.startswith("  候选处方"):
            skip = True
            continue
        if skip and line.startswith("    - "):
            continue
        skip = False
        keep.append(line)
    return "\n".join(keep)


# ---------------------------------------------------------------- 复盘

ALIASES = {"occupancy": "occ", "occ": "occ", "dram": "dram_pct", "dram_pct": "dram_pct", "overfetch": "overfetch",
           "regs": "regs", "registers": "regs", "waves": "waves", "long_scoreboard": "long_sb", "long_sb": "long_sb",
           "lsb": "long_sb", "l2": "l2_hit", "l2_hit": "l2_hit", "sector": "sector_ld", "sector_ld": "sector_ld",
           "bytes": "bytes_mb", "bytes_mb": "bytes_mb", "mb": "bytes_mb", "imbalance": "imbalance",
           "local_ld": "local_ld", "spill": "local_ld", "smem": "smem_kb", "smem_kb": "smem_kb", "launches": "launches",
           "time": "time_us", "time_us": "time_us"}
PRED = re.compile(r"([A-Za-z_0-9]+)\s*[:=]?\s*(-?[\d.]+)\s*(?:→|->|=>|to)\s*(-?[\d.]+)")


def parse_predicted_metrics(text: str | None) -> dict:
    """'#3 occupancy 30→50, dram_pct 71→85' → {'case_index': 3, 'metrics': {'occ': (30, 50), ...}}"""
    if not text:
        return {}
    out: dict = {"metrics": {}}
    if m := re.search(r"#(\d+)", text):
        out["case_index"] = int(m[1])
    for name, a, b in PRED.findall(text):
        key = ALIASES.get(name.lower())
        if key:
            try:
                out["metrics"][key] = (float(a), float(b))
            except ValueError:
                continue
    return out if out["metrics"] else {}


def reflect(prediction: dict, parent: dict | None, child: dict | None, faster: bool | None,
            prescription: str | None = None) -> dict | None:
    """自动复盘（不需要 agent 写）：预测的指标有没有按方向变 × 用例有没有变快。"""
    if not prediction or not parent or not child:
        return None
    moved, details = [], []
    for key, (a, b) in prediction["metrics"].items():
        before, after = parent.get(key), child.get(key)
        if before is None or after is None:
            continue
        want = b - a
        got = after - before
        ok = (abs(want) < 1e-9 and abs(got) < 0.05 * max(abs(before), 1)) or (
            abs(want) >= 1e-9 and got * want > 0 and abs(got) >= 0.3 * abs(want))
        moved.append(ok)
        details.append(f"{key} {before:.3g}→{after:.3g}（预测 {a:g}→{b:g}）{'✓' if ok else '✗'}")
    if not moved:
        return None
    metric_ok = sum(moved) >= (len(moved) + 1) // 2
    if metric_ok and faster:
        verdict, label = "effective", "诊断对，修法有效 → 记为有效机制"
    elif metric_ok and not faster:
        verdict, label = "wrong_bottleneck", "指标按预测变了但没变快 → 瓶颈不在这里，此用例不再试同类处方"
    elif not metric_ok and faster:
        verdict, label = "lucky", "变快了但不是因为预测的机制 → 记下实际变化的指标，别把功劳记给这个处方"
    else:
        verdict, label = "not_applied", "预测的指标没变、也没变快 → 修法没真正生效，查实现（或换一种写法实现同一处方）"
    return {"verdict": verdict, "label": label, "details": details, "prescription": prescription,
            "case": child.get("case")}


def render_reflection(r: dict | None) -> str:
    if not r:
        return ""
    head = f"诊断复盘 {r.get('case') or ''}" + (f"（{r['prescription']}）" if r.get("prescription") else "")
    return f"{head}：{r['label']}\n  " + "；".join(r["details"])
