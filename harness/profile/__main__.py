"""python -m harness.profile --csv out.csv            # 解析已有 ncu 输出
   python -m harness.profile -- <被测命令...>         # 运行 ncu 并输出摘要
摘要写到 stdout（给 agent 看的就是这段文本）。"""
import argparse, sys
from pathlib import Path
from .ncu_summary import aggregate, parse_csv, profile, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--csv", type=Path)
ap.add_argument("--kernel-regex")
ap.add_argument("--nvtx-range")
ap.add_argument("--top", type=int, default=3)
ap.add_argument("cmd", nargs=argparse.REMAINDER)
a = ap.parse_args()
if a.csv:
    print(summarize(aggregate(parse_csv(a.csv.read_text())), a.top))
elif a.cmd:
    cmd = a.cmd[1:] if a.cmd[0] == "--" else a.cmd
    try:
        print(profile(cmd, kernel_regex=a.kernel_regex, nvtx_range=a.nvtx_range)[0])
    except (RuntimeError, OSError) as e:
        print(f"[profile error] {e}", file=sys.stderr); sys.exit(2)
else:
    ap.error("需要 --csv 或被测命令")
