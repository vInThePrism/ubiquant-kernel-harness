"""python -m harness.review <measure|confirm|screen> ...

measure  在有 GPU 的机器上，对基线与候选在多种条件下轮流先跑，写 timings.tsv + checks.log
confirm  读 timings.tsv + checks.log：胜轮、节省量中位数、极值、轮间 MAD、逐用例收益、最大回退项、源码哈希核对
screen   初筛：多个候选 vs 基线，按用例列出节省量最大的前几个

审查标准见 docs/knowledge/iquest/ITERATION_REVIEW.md。结果里的 decision 只是自动建议；
是否试投官网仍由你决定（正式赛每次 Submit 需要人确认）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import paired


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("measure")
    m.add_argument("--problem", required=True)
    m.add_argument("--baseline", type=Path, required=True)
    m.add_argument("--candidate", type=Path, required=True)
    m.add_argument("--conditions", nargs="+", default=["cold", "fixed"])
    m.add_argument("--groups", type=int, default=5)
    m.add_argument("--iters", type=int, default=65)
    m.add_argument("--out", type=Path, required=True)

    c = sub.add_parser("confirm")
    c.add_argument("timings", type=Path)
    c.add_argument("log", type=Path)
    c.add_argument("--cases", type=int, required=True)
    c.add_argument("--groups", type=int, required=True)
    c.add_argument("--conditions", nargs="+", required=True)
    c.add_argument("--decision-conditions", nargs="+")
    c.add_argument("--samples", type=int)
    c.add_argument("--baseline-source", type=Path, help="核对日志里的 BASELINE_SHA256")
    c.add_argument("--candidate-source", type=Path, help="核对日志里的 CANDIDATE_SHA256")

    s = sub.add_parser("screen")
    s.add_argument("timings", type=Path)
    s.add_argument("--limit", type=int, default=3)
    s.add_argument("--baseline", default="baseline")

    a = ap.parse_args(argv)
    if a.cmd == "measure":
        from .measure import measure
        info = measure(a.problem, a.baseline, a.candidate, conditions=a.conditions, groups=a.groups,
                       iters=a.iters, out_dir=a.out)
        print(json.dumps(info, ensure_ascii=False))
        return 0 if info["all_passed"] else 1
    if a.cmd == "screen":
        print(json.dumps(paired.screen(a.timings.read_bytes(), limit=a.limit, baseline=a.baseline),
                         ensure_ascii=False, indent=1))
        return 0
    log = a.log.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    report = paired.confirm(a.timings.read_bytes(), log, cases=a.cases, groups=a.groups, conditions=a.conditions,
                            decision_conditions=a.decision_conditions, samples=a.samples)
    if a.baseline_source or a.candidate_source:
        if not (a.baseline_source and a.candidate_source):
            ap.error("--baseline-source and --candidate-source go together")
        report["source"] = paired.verify_source_hashes(
            log, paired.sha256_file(a.baseline_source), paired.sha256_file(a.candidate_source))
    report["notes"] = paired.condition_split(report)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
