"""在多种输入/缓存条件下，让基线与候选轮流先跑，产出 harness.review.paired 能读的计时表和日志。

每个 (批次, 条件) 各起一次独立的 `python -m harness.local all` 进程：L2 配额等跨调用状态不会在两版之间泄漏；
奇数批次先跑基线，偶数批次先跑候选，用来分辨"收益"和"跑在前面/后面"的差别。

条件 -> HARNESS_CACHE（见 harness/local/protocol.py）：
  cold     计时前用 4 倍 L2 的缓冲区冲刷缓存
  fixed    warm：同一输入重复调用，数据可能已在 L2
  platform 默认口径，不额外处理
"轮换 16 对地址"这一档本仓库的本地评测还没有实现（bench 每次迭代重新生成输入，分配器可能复用同一地址），
所以这里不假装测了它；需要时在 harness/local/run.py 加一个 HARNESS_CACHE 取值，再把它登记到 CONDITIONS。

必须在有 GPU 的机器上运行（远程 H20 模式下，在 H20 机器上跑，再把 TSV/日志拷回来给 confirm）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .paired import sha256_file

REPO = Path(__file__).resolve().parents[2]
CONDITIONS = {"cold": "cold", "fixed": "warm", "platform": "platform"}


def run_local(problem: str, file: Path, cache: str, iters: int, timeout: int = 1800) -> dict:
    env = {**os.environ, "HARNESS_CACHE": cache}
    proc = subprocess.run(
        [sys.executable, "-m", "harness.local", "all", "--problem", problem, "--file", str(file), "--iters", str(iters)],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    return {"status": "DriverError", "reason": (proc.stderr or proc.stdout)[-400:]}


def measure(problem: str, baseline: Path, contender: Path, *, conditions: list[str], groups: int, iters: int,
            out_dir: Path, runner=run_local) -> dict:
    """返回 {'timings','log','cases','conditions','groups'} 的路径与参数，供 `confirm` 使用。"""
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown condition {unknown}; known: {sorted(CONDITIONS)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, log, n_cases, failed = [], [], None, False
    log.append(f"BASELINE_SHA256 {sha256_file(baseline)}")
    log.append(f"CANDIDATE_SHA256 {sha256_file(contender)}")
    for group in range(1, groups + 1):
        order = [("baseline", baseline), ("contender", contender)]
        if group % 2 == 0:
            order.reverse()
        for condition in conditions:
            results = {name: runner(problem, path, CONDITIONS[condition], iters) for name, path in order}
            bad = [n for n, r in results.items() if r.get("status") != "Accepted" or not r.get("cases")]
            if bad:
                failed = True
                log.append(f"FAIL {condition} group={group} {bad} "
                           f"{[results[n].get('status') or results[n].get('reason') for n in bad]}")
                continue
            lengths = {len(r["cases"]) for r in results.values()}
            if len(lengths) != 1:
                failed = True
                log.append(f"FAIL {condition} group={group} case count differs {lengths}")
                continue
            n_cases = lengths.pop()
            for i in range(n_cases):
                samples = None
                for name, r in results.items():
                    case = r["cases"][i]
                    values = case.get("samples_us") or [case["median_us"]]
                    samples = len(values) if samples is None else min(samples, len(values))
                    for k, v in enumerate(values):
                        rows.append((group, condition, i, k, name, v))
                # 两版取相同的样本数，保证成对
                rows[:] = [r for r in rows if not (r[0] == group and r[1] == condition and r[2] == i and r[3] >= samples)]
                log.append(f"PASS confirm {condition} group={group} case={i + 1} candidates=2 samples={samples}")
    timings = out_dir / "timings.tsv"
    timings.write_text("group\tcondition\tcase\tround\tcandidate\tus\n"
                       + "".join(f"{g}\t{c}\t{i}\t{k}\t{n}\t{v}\n" for g, c, i, k, n, v in rows))
    logfile = out_dir / "checks.log"
    logfile.write_text("\n".join(log) + "\n")
    return {"timings": str(timings), "log": str(logfile), "cases": n_cases, "groups": groups,
            "conditions": conditions, "all_passed": not failed}
