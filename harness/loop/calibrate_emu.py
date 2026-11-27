"""用已有的 H20 官方成绩校准模拟机：模拟机判断“谁更快”和 H20 官方是否一致。

做法：从 archive/platform_results.jsonl 取本题提交过、源码还在 archive/candidates/ 的候选（同源码去重），
按官方总时间均匀挑 N 个，在当前 A 轨 GPU（例如开了 78 SM 模拟的 H100）上逐个重测，然后算：
- 两两排序一致率：任取两个候选，模拟机判断的快慢和 H20 官方一致的比例（官方差距 < 0.5% 的对子算噪声，不计）；
- 逐用例换算比例：H20 官方耗时 ÷ 模拟机耗时（中位数），用来把模拟机结果换算成大致的 H20 耗时；
- 平台噪声：同一源码多次提交的官方总时间差。
一致率 ≥ 80% → 模拟机可以当 A 轨筛候选；否则只用来跑 ncu 诊断，排序以平台 Run 为准。

用法：python -m harness.loop.calibrate_emu --problem rms-norm [--max 10]
（需要 HARNESS_GPU_SSH 指向 GPU 机；结果写入 problems/<题>/scratch/emu_calibration.json）
"""
from __future__ import annotations

import ast
import json
import os
import statistics
import sys
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _cases(value):
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []
    return [c for c in value or [] if isinstance(c, dict) and c.get("name")]


def submissions(slug: str, repo: Path = REPO) -> list[dict]:
    """本题 ACCEPTED 的提交，按源码去重；同源码多次提交保留全部官方总时间（估平台噪声）。"""
    rows: dict[str, dict] = {}
    path = repo / "archive" / "platform_results.jsonl"
    if not path.is_file():
        return []
    for line in path.read_text().splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("problem") != slug or d.get("cmd") != "submit" or str(d.get("status")).upper() != "ACCEPTED":
            continue
        try:
            total = float(d.get("total_us"))
        except (TypeError, ValueError):
            continue
        rel = str(d.get("file", ""))
        if "archive/candidates/" in rel:
            rel = "archive/candidates/" + rel.split("archive/candidates/", 1)[1]
        source = repo / rel
        sha = d.get("code_sha256") or rel
        if not source.is_file():
            continue
        entry = rows.setdefault(sha, {"sha": sha, "file": source, "totals": [], "cases": {}})
        entry["totals"].append(total)
        for case in _cases(d.get("cases")):
            if isinstance(case.get("runtime_us"), (int, float)):
                entry["cases"].setdefault(case["name"], []).append(case["runtime_us"])
    out = []
    for entry in rows.values():
        entry["official_us"] = statistics.median(entry["totals"])
        entry["official_cases"] = {k: statistics.median(v) for k, v in entry["cases"].items()}
        out.append(entry)
    return sorted(out, key=lambda e: e["official_us"])


def spread_pick(items: list, n: int) -> list:
    if len(items) <= n:
        return list(items)
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def pairwise_agreement(official: list[float], measured: list[float], min_rel: float = 0.005) -> tuple[float | None, int]:
    """官方差距 ≥ min_rel 的对子里，模拟机判断的快慢方向与官方一致的比例。"""
    agree = total = 0
    for i, j in combinations(range(len(official)), 2):
        a, b = official[i], official[j]
        if abs(a - b) < min_rel * min(a, b):
            continue
        total += 1
        agree += (a < b) == (measured[i] < measured[j])
    return (agree / total if total else None), total


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if isinstance(r.get("measured_us"), (int, float))]
    agreement, pairs = pairwise_agreement([r["official_us"] for r in ok], [r["measured_us"] for r in ok])
    ratios: dict[str, list[float]] = {}
    case_agreement = {}
    names = sorted({name for r in ok for name in r.get("official_cases", {})})
    for name in names:
        both = [r for r in ok if name in r.get("official_cases", {}) and name in r.get("measured_cases", {})]
        for r in both:
            ratios.setdefault(name, []).append(r["official_cases"][name] / r["measured_cases"][name])
        value, n = pairwise_agreement([r["official_cases"][name] for r in both],
                                      [r["measured_cases"][name] for r in both], 0.01)
        case_agreement[name] = {"agreement": value, "pairs": n}
    noise = [max(r["totals"]) - min(r["totals"]) for r in ok if len(r["totals"]) > 1]
    verdict = ("模拟机排序与 H20 官方基本一致，可以当 A 轨筛候选" if agreement is not None and agreement >= 0.8 else
               "排序一致率不够，模拟机只用来跑 ncu 诊断；候选排序以平台 Run 为准" if agreement is not None else
               "可比较的候选对子太少，无法判断")
    return {"candidates": len(ok), "pairs": pairs, "agreement": agreement, "verdict": verdict,
            "case_ratio_official_over_measured": {k: round(statistics.median(v), 3) for k, v in ratios.items()},
            "case_agreement": case_agreement,
            "platform_noise_us": round(statistics.median(noise), 2) if noise else None,
            "rows": [{"file": str(r["file"].relative_to(REPO)) if r["file"].is_relative_to(REPO) else str(r["file"]),
                      "official_us": r["official_us"], "measured_us": r.get("measured_us")} for r in rows]}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="用已有的 H20 官方成绩校准 A 轨（大卡模拟）")
    ap.add_argument("--problem", required=True)
    ap.add_argument("--max", type=int, default=10)
    ap.add_argument("--gpu-ssh", default=os.getenv("HARNESS_GPU_SSH"))
    ap.add_argument("--gpu-python", default=os.getenv("HARNESS_GPU_PYTHON", "python3"))
    a = ap.parse_args(argv)
    if not a.gpu_ssh:
        ap.error("需要 --gpu-ssh 或 HARNESS_GPU_SSH")
    from .driver import ProblemCfg
    from .remote import RemoteGpu
    cfg = ProblemCfg.load(a.problem)
    gpu = RemoteGpu(a.gpu_ssh, a.gpu_python, REPO, cfg.slug)
    cfg.gpu_worker = gpu
    print(json.dumps({"emulation": gpu.emulation}, ensure_ascii=False), flush=True)
    rows = spread_pick(submissions(cfg.slug), a.max)
    if len(rows) < 3:
        ap.error("本题可用于校准的官方提交不足 3 个（需要 archive/candidates 里还留着源码）")
    for i, row in enumerate(rows, 1):
        result = gpu.evaluate(cfg, row["file"])
        if str(result.get("status")).upper() == "ACCEPTED":
            row["measured_us"] = result.get("total_us")
            measured = [(c["name"], c["median_us"]) for c in result.get("cases") or []]
            official = list(row["official_cases"])
            if official and not set(official) & {n for n, _ in measured} and len(official) == len(measured):
                measured = [(o, us) for o, (_, us) in zip(official, measured)]   # 名字对不上但个数相同：按顺序对
            row["measured_cases"] = dict(measured)
        print(json.dumps({"progress": f"{i}/{len(rows)}", "official_us": row["official_us"],
                          "measured_us": row.get("measured_us")}), flush=True)
    summary = summarize(rows)
    summary["emulation"] = gpu.emulation
    out = cfg.dir / "scratch" / "emu_calibration.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
