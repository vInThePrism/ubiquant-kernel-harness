"""Profile a target or read an existing raw NCU CSV, preserving launch identity."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from .diagnose import report
from .ncu_summary import collect, collect_cold_times, collect_rules, parse_csv, summarize
from .rules import top_rules

ap = argparse.ArgumentParser()
ap.add_argument("--csv", type=Path)
ap.add_argument("--kernel-regex")
ap.add_argument("--nvtx-range")
ap.add_argument("--top", type=int, default=3)
ap.add_argument("--json", action="store_true")
ap.add_argument("cmd", nargs=argparse.REMAINDER)
a = ap.parse_args()
try:
    if a.csv:
        rows, missing = parse_csv(a.csv.read_text()), None
    elif a.cmd:
        cmd = a.cmd[1:] if a.cmd[0] == "--" else a.cmd
        rows, missing = collect(cmd, kernel_regex=a.kernel_regex, nvtx_range=a.nvtx_range)
    else:
        ap.error("需要 --csv 或被测命令")
    data = report(rows)
    data["unavailable_metrics"] = missing
    if a.cmd and not a.csv:
        kw = dict(kernel_regex=a.kernel_regex, nvtx_range=a.nvtx_range)
        # 尽力而为的附加信息：ncu 自带规则（预计加速）、源码热点、冷 L2 耗时。失败不影响主指标。
        try:
            cold = collect_cold_times(cmd, **kw)
            if len(cold) == len(data["launches"]):
                for launch, us in zip(data["launches"], cold):
                    launch["cold_us"] = us
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
            pass
        try:
            extra = collect_rules(cmd, **kw)
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
            extra = {"rules_error": str(exc)[:300]}
        per_kernel = extra.pop("rules", None)
        if per_kernel:
            if len(per_kernel) == len(data["launches"]):
                for launch, rules in zip(data["launches"], per_kernel):
                    launch["ncu_rules"] = top_rules(rules)
            data["ncu_rules"] = top_rules([r for rules in per_kernel for r in rules])
        data.update(extra)
    if a.json:
        print(json.dumps(data, ensure_ascii=False))
    else:
        launches = sorted(rows, key=lambda row: -row["metrics"]["gpu__time_duration.sum"])
        print(summarize([{**row, "kernel": f"launch {row['launch_id']} {row['kernel']}", "launches": 1}
                         for row in launches], a.top))
except (RuntimeError, ValueError, OSError) as exc:
    print(json.dumps({"status": "unavailable", "detail": str(exc)}), file=sys.stderr)
    sys.exit(2)
