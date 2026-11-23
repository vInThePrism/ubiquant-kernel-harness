"""Profile a target or read an existing raw NCU CSV, preserving launch identity."""
import argparse
import json
import sys
from pathlib import Path
from .diagnose import report
from .ncu_summary import collect, parse_csv, summarize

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
    if a.json:
        print(json.dumps(data, ensure_ascii=False))
    else:
        launches = sorted(rows, key=lambda row: -row["metrics"]["gpu__time_duration.sum"])
        print(summarize([{**row, "kernel": f"launch {row['launch_id']} {row['kernel']}", "launches": 1}
                         for row in launches], a.top))
except (RuntimeError, ValueError, OSError) as exc:
    print(json.dumps({"status": "unavailable", "detail": str(exc)}), file=sys.stderr)
    sys.exit(2)
