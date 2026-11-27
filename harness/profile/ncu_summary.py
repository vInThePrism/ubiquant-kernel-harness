"""ncu → 紧凑诊断摘要（纯脚本，零 token）。

指标集以 meta-pytorch/KernelAgent 的 ncu_profiler.py（Apache-2.0）为基础，补充 Hopper 相关项。
两阶段（KernelPro 思路）：先按 SOL% 判大类，再只输出该类相关指标，每个 kernel ≈10 行。
"""
from __future__ import annotations

import csv
import io
import math
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

METRICS = [
    "sass__inst_executed_per_opcode",
    # 时间与规模
    "gpu__time_duration.sum", "launch__grid_size", "launch__block_size", "launch__waves_per_multiprocessor",
    # 第一阶段：SOL
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum", "dram__bytes_write.sum",
    # 访存细节
    "lts__t_sector_hit_rate.pct", "l1tex__t_sector_hit_rate.pct",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    # 计算细节
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_fp32.avg.pct_of_peak_sustained_active",
    # occupancy 与资源
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread", "launch__shared_mem_per_block_allocated",
    "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_blocks",
    "smsp__sass_inst_executed_op_local_ld.sum", "launch__occupancy_limit_warps",
    # 访存受限诊断（memdiag）：写的 sector 利用率、SM 间负载是否均衡、设备 SM 数
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct",
    "sm__cycles_active.max", "sm__cycles_active.avg", "device__attribute_multiprocessor_count",
    # stall 原因（每活跃 warp 的占比）
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_memory_dependency_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct",
]
STALL_PREFIX = "smsp__warp_issue_stalled_"
STALL_MEANING = {
    "long_scoreboard": "等全局/L2 内存 → 加深流水(cp.async/TMA 多 stage)、提高复用",
    "short_scoreboard": "等 shared memory/特殊函数 → 查 smem 访问模式与 bank conflict",
    "barrier": "等 __syncthreads → 减少同步、warp specialization",
    "memory_dependency": "访存依赖 → 预取、拆开依赖链",
    "mio_throttle": "smem/指令队列拥塞 → 向量化 smem 访问、ldmatrix",
    "math_pipe_throttle": "计算管线满 → 已计算受限，换更快管线(tensor core)",
    "wait": "固定延迟依赖 → 增加 ILP",
    "lg_throttle": "全局访存指令太多 → 向量化(128-bit)加载",
    "branch_resolving": "分支 → 去分支/统一控制流",
}


def measurement_flags() -> list[str]:
    """缓存与频率状态。ncu 默认每次重放前清空缓存、把频率锁在基础频率，和平台连续计时不一样。
    默认都不动（none），让 L2 命中率、耗时更接近真实运行；HARNESS_NCU_CACHE=all / HARNESS_NCU_CLOCK=base 可改回。"""
    cache = os.getenv("HARNESS_NCU_CACHE", "none")
    clock = os.getenv("HARNESS_NCU_CLOCK", "none")
    return [f"--cache-control={cache}", f"--clock-control={clock}"]


def ncu_command(target_cmd: list[str], kernel_regex: str | None = None, launch_skip: int = 0,
                launch_count: int | None = None, nvtx_range: str | None = None,
                metrics=None, sections=None, output=None, measure=None) -> list[str]:
    cmd = ["ncu", "--target-processes=all", "--kernel-name-base=mangled", "--replay-mode=kernel",
           f"--launch-skip={launch_skip}", *(measure if measure is not None else measurement_flags())]
    if output is None:
        cmd += ["--csv", "--page=raw", "--print-units=base"]
    else:
        cmd += ["-f", "-o", str(output)]
    if metrics is not None or sections is None:
        cmd.append(f"--metrics={','.join(metrics or METRICS)}")
    for section in sections or ():
        cmd.append(f"--section={section}")
    if "sass__inst_executed_per_opcode" in (metrics or (METRICS if sections is None else ())):
        cmd.extend(["--print-metric-instances", "details"])
    if launch_count is not None:
        cmd.append(f"--launch-count={launch_count}")
    if nvtx_range:
        cmd.extend(["--nvtx", "--nvtx-include", nvtx_range + "/"])
    if kernel_regex:
        cmd.append(f"--kernel-name=regex:{kernel_regex}")
    return cmd + target_cmd


# ncu 自带规则依赖这些 section；SourceCounters 同时给出按源码行的 stall 采样（需要 -lineinfo）
RULE_SECTIONS = ("SpeedOfLight", "LaunchStats", "Occupancy", "MemoryWorkloadAnalysis",
                 "MemoryWorkloadAnalysis_Tables", "WarpStateStats", "SchedulerStats", "SourceCounters")


def _num(v: str) -> float | None:
    try:
        x = float(v.replace(",", ""))
        return x if math.isfinite(x) else None
    except (ValueError, AttributeError):
        return None


def parse_csv(text: str) -> list[dict]:
    """解析 `ncu --csv --page=raw`：首行表头，第二行单位，之后每行一次 kernel 启动。"""
    lines = [l for l in text.splitlines() if l.startswith('"')]
    if len(lines) < 3:
        return []
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    header, units, data = rows[0], rows[1], rows[2:]
    out = []
    for index, r in enumerate(data):
        d = dict(zip(header, r))
        rec = {"kernel": d.get("Kernel Name", "?"), "metrics": {}, "row": index,
               "launch_id": d.get("ID"), "process": d.get("Process ID"), "device": d.get("Device"),
               "context": d.get("Context"), "stream": d.get("Stream"), "grid": d.get("Grid Size"),
               "block": d.get("Block Size")}
        for h, u in zip(header, units):
            if h.startswith("sass__inst_executed_per_opcode"):
                raw = d.get(h, "")
                counts = rec.setdefault("executed_opcodes", {})
                for op, count in re.findall(r"\b([A-Z][A-Z0-9_]*)\s*[:=]\s*(\d[\d,]*)", raw):
                    counts[op] = int(count.replace(",", ""))
                op = re.search(r"[\[(]([A-Z][A-Z0-9_]*)[\])]", h)
                if op and _num(raw) is not None:
                    counts[op[1]] = int(_num(raw))
                if not counts:
                    rec["opcode_raw"] = raw[:4000]
                continue
            if "__" in h:
                x = _num(d.get(h, ""))
                if x is not None:
                    if h == "gpu__time_duration.sum":  # 统一成 μs
                        factor = {"nsecond": .001, "ns": .001, "usecond": 1, "us": 1, "µs": 1,
                                  "msecond": 1000, "ms": 1000, "second": 1e6, "s": 1e6}.get(u.strip())
                        if factor is None:
                            continue
                        x *= factor
                    rec["metrics"][h] = x
        out.append(rec)
    return out


def aggregate(launches: list[dict]) -> list[dict]:
    """Optional grouped view. Preserve launch identities even within matching geometry."""
    groups = defaultdict(list)
    for launch in launches:
        key = tuple(launch.get(k) for k in ("kernel", "case", "device", "process", "context", "stream", "grid", "block"))
        geometry = tuple(launch["metrics"].get(k) for k in ("launch__grid_size", "launch__block_size"))
        groups[key + geometry].append(launch)
    res = []
    for key, rows in groups.items():
        name = key[0]
        ms = [row["metrics"] for row in rows]
        t = [m.get("gpu__time_duration.sum", 0.0) for m in ms]
        tot = sum(t) or 1.0
        agg = {}
        for key in {k for m in ms for k in m}:
            vals = [(m[key], w) for m, w in zip(ms, t) if key in m]
            agg[key] = sum(v * w for v, w in vals) / (sum(w for _, w in vals) or 1.0)
        agg["gpu__time_duration.sum"] = sum(t)
        res.append({"kernel": name, "launches": len(ms), "metrics": agg, "records": rows})
    return sorted(res, key=lambda r: -r["metrics"]["gpu__time_duration.sum"])


def classify(m: dict) -> str:
    if "sm__throughput.avg.pct_of_peak_sustained_elapsed" not in m or not any(
        key in m for key in ("dram__throughput.avg.pct_of_peak_sustained_elapsed",
                             "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed")
    ):
        return "unknown"
    sm = m.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", 0)
    mem = max(m.get("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", 0),
              m.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", 0))
    if max(sm, mem) < 60:
        return "underutilized"
    return "memory" if mem >= sm else "compute"


def _short(name: str, n: int = 60) -> str:
    base = name.split("(")[0]
    return base if len(base) <= n else base[: n - 3] + "..."


def summarize(kernels: list[dict], top: int = 3) -> str:
    total = sum(k["metrics"]["gpu__time_duration.sum"] for k in kernels) or 1.0
    out = [f"ncu: {len(kernels)} 个 kernel，总时间 {total:.1f} μs"]
    for k in kernels[:top]:
        m = k["metrics"]
        g = lambda key, d=float("nan"): m.get(key, d)
        cls = classify(m)
        out.append(f"\n[{_short(k['kernel'])}] {g('gpu__time_duration.sum'):.1f} μs ({100*g('gpu__time_duration.sum')/total:.0f}%), "
                   f"{k['launches']} 次, grid={g('launch__grid_size'):.0f} block={g('launch__block_size'):.0f} "
                   f"waves={g('launch__waves_per_multiprocessor'):.2f}")
        out.append(f"  类别={cls}  SM-SOL={g('sm__throughput.avg.pct_of_peak_sustained_elapsed'):.0f}%  "
                   f"MEM-SOL={g('gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed'):.0f}%  "
                   f"DRAM={g('dram__throughput.avg.pct_of_peak_sustained_elapsed'):.0f}%")
        out.append(f"  资源: regs={g('launch__registers_per_thread'):.0f} smem={g('launch__shared_mem_per_block_allocated')/1024:.0f}KiB "
                   f"occ={g('sm__warps_active.avg.pct_of_peak_sustained_active'):.0f}% "
                   f"限制(reg/smem/blk)={g('launch__occupancy_limit_registers'):.0f}/{g('launch__occupancy_limit_shared_mem'):.0f}/"
                   f"{g('launch__occupancy_limit_blocks'):.0f} local_ld={g('smsp__sass_inst_executed_op_local_ld.sum'):.0f}")
        if cls == "memory":
            out.append(f"  访存: L2命中={g('lts__t_sector_hit_rate.pct'):.0f}% L1命中={g('l1tex__t_sector_hit_rate.pct'):.0f}% "
                       f"sector利用率={g('smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct'):.0f}% "
                       f"读={g('dram__bytes_read.sum')/1e6:.1f}MB 写={g('dram__bytes_write.sum')/1e6:.1f}MB "
                       f"smem冲突={g('l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum'):.0f}")
        else:
            out.append(f"  计算: tensor管线={g('sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed'):.0f}% "
                       f"tensor指令={g('sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active'):.0f}% "
                       f"fp32指令={g('sm__inst_executed_pipe_fp32.avg.pct_of_peak_sustained_active'):.0f}% "
                       f"smem冲突={g('l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum'):.0f}")
        stalls = sorted(((key[len(STALL_PREFIX):].replace("_per_warp_active.pct", ""), v)
                         for key, v in m.items() if key.startswith(STALL_PREFIX)), key=lambda x: -x[1])[:3]
        if stalls:
            out.append("  主要 stall: " + "; ".join(f"{s} {v:.0f}%（{STALL_MEANING.get(s, '')}）" for s, v in stalls))
    return "\n".join(out)


def collect(target_cmd: list[str], **kw):
    query = subprocess.run(["ncu", "--query-metrics", "--query-metrics-mode", "all"], capture_output=True, text=True)
    if query.returncode:
        raise RuntimeError((query.stderr or query.stdout)[-1200:])
    available = set(re.findall(r"\b[a-z][a-z0-9]*__[a-z0-9_.]+", query.stdout))
    metrics = [m for m in METRICS if m in available]
    if "gpu__time_duration.sum" not in metrics:
        raise RuntimeError("ncu metric query missing gpu__time_duration.sum")
    p = subprocess.run(ncu_command(target_cmd, metrics=metrics, **kw), capture_output=True, text=True)
    if "ERR_NVGPUCTRPERM" in p.stdout + p.stderr:
        raise RuntimeError("ncu 无 GPU 性能计数器权限（ERR_NVGPUCTRPERM）")
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout)[-1500:])
    launches = parse_csv(p.stdout)
    if not launches or any(row["metrics"].get("gpu__time_duration.sum", 0) <= 0 for row in launches):
        raise RuntimeError("ncu 没有采到有效 launch：" + (p.stderr or p.stdout)[-1000:])
    return launches, [metric for metric in METRICS if metric not in metrics]


def collect_rules(target_cmd: list[str], **kw) -> dict:
    """第二次 ncu：采 ncu 自带规则所需的 section，再从报告里导出规则（含预计加速）和源码热点。
    尽力而为：任何一步失败都只返回空结果，不影响主指标。HARNESS_NCU_RULES=0 关闭。"""
    if os.getenv("HARNESS_NCU_RULES") == "0":
        return {}
    from .rules import parse_rules, parse_source_hotspots
    out: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        rep = Path(tmp) / "rules"
        p = subprocess.run(ncu_command(target_cmd, sections=RULE_SECTIONS, output=rep, **kw),
                           capture_output=True, text=True, timeout=900)
        report = rep.with_suffix(".ncu-rep")
        if p.returncode or not report.exists():
            return {"rules_error": (p.stderr or p.stdout)[-300:]}
        details = subprocess.run(["ncu", "-i", str(report), "--page", "details"], capture_output=True, text=True)
        out["rules"] = parse_rules(details.stdout) if details.returncode == 0 else []
        for view in ("cuda", "sass"):
            source = subprocess.run(["ncu", "-i", str(report), "--page", "source", "--csv", f"--print-source={view}"],
                                    capture_output=True, text=True)
            if source.returncode == 0 and (hot := parse_source_hotspots(source.stdout)):
                out["hotspots"], out["hotspot_view"] = hot, view
                break
    return out


def collect_cold_times(target_cmd: list[str], **kw) -> list[float]:
    """冷缓存（每次重放前清 L2）下各 launch 的耗时，和主采样（不清缓存）对比 → 让数据留在 L2 能省多少。
    HARNESS_NCU_COLD=0 关闭。"""
    if os.getenv("HARNESS_NCU_COLD") == "0":
        return []
    p = subprocess.run(ncu_command(target_cmd, metrics=["gpu__time_duration.sum"],
                                   measure=["--cache-control=all", "--clock-control=none"], **kw),
                       capture_output=True, text=True, timeout=600)
    if p.returncode:
        return []
    return [row["metrics"].get("gpu__time_duration.sum", 0.0) for row in parse_csv(p.stdout)]


def profile(target_cmd: list[str], **kw) -> tuple[str, list[dict]]:
    launches, missing = collect(target_cmd, **kw)
    ks = aggregate(launches)
    return f"不可用指标 {len(missing)}/{len(METRICS)}（nan=未采集）\n" + summarize(ks), ks
