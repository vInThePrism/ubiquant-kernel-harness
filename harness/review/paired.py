"""成对计时的审查统计：胜轮、节省量中位数、极值、轮间 MAD、逐用例收益、最大回退项。

方法与表头格式移植自 ForgeKernel 竞赛 harness（OpenBMB/ForgeKernel，Apache-2.0，见 NOTICE.iquest），
去掉了它对候选库（store）的依赖：这里只读 TSV 与日志，结果是一个普通 dict。

计时表（制表符分隔）表头：group, condition, case, round, candidate, us
  group     从 1 开始的独立批次（一次完整的 基线/候选 对跑）
  condition 输入条件名（cold / fixed / platform ...）
  case      从 0 开始的用例序号，按题目顺序
  round     从 0 开始的样本号
  candidate 'baseline' 或 'contender'（初筛可有多个候选名）
  us        微秒

评分口径：总延迟题。每个 (条件, 批次) 先对每个用例取样本中位数，再把各用例的中位数相加；
"节省量" = 基线合计 - 候选合计（正数 = 候选更快）。
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

FIELDS = {"condition", "group", "case", "round", "candidate", "us"}


class ReviewError(ValueError):
    pass


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ReviewError(message)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cells(raw: bytes) -> dict:
    """{(condition, group, case): {candidate: {round: us}}}"""
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t")
    _require(FIELDS.issubset(reader.fieldnames or []), "timings need group, condition, case, round, candidate and us")
    cells: dict = defaultdict(lambda: defaultdict(dict))
    for row in reader:
        group, case, sample = (int(row[k]) for k in ("group", "case", "round"))
        condition, name, runtime = row["condition"], row["candidate"], float(row["us"])
        _require(group >= 1 and case >= 0 and sample >= 0 and condition and name, "invalid timing coordinates")
        _require(math.isfinite(runtime) and runtime > 0, "expected positive finite microseconds")
        values = cells[condition, group, case][name]
        _require(sample not in values, f"duplicate timing at line {reader.line_num}")
        values[sample] = runtime
    _require(cells, "no timings")
    return cells


def spread_stats(savings: list[float]) -> dict:
    """一组轮间节省量 -> 胜轮 / 中位数 / 极值 / MAD。轮数很少时 `rounds_us` 保留每轮原值。"""
    _require(len(savings) > 0, "no rounds")
    mid = median(savings)
    return {
        "rounds": len(savings),
        "wins": sum(x > 0 for x in savings),
        "median_saved_us": mid,
        "min_saved_us": min(savings),
        "max_saved_us": max(savings),
        "mad_us": median(abs(x - mid) for x in savings),
        "rounds_us": list(savings),
    }


def worst_case(per_case_saved: list[float]) -> dict | None:
    """逐用例节省量里回退最大的一项（候选更慢），没有回退返回 None。"""
    if not per_case_saved:
        return None
    worst = min(range(len(per_case_saved)), key=per_case_saved.__getitem__)
    return {"case": worst, "slower_us": -per_case_saved[worst]} if per_case_saved[worst] < 0 else None


_PASS = re.compile(r"^PASS \S+ (\S+) group=(\d+) case=(\d+) candidates=(\d+) samples=(\d+)$", re.M)
_FAILED = re.compile(r"^\s*(?:\w+_FAIL(?:ED)?|FAIL(?:ED)?|ERROR|Traceback)\b", re.I | re.M)


def confirm(raw: bytes, log: str, *, cases: int, groups: int, conditions: list[str],
            decision_conditions: list[str] | None = None, samples: int | None = None) -> dict:
    """基线 vs 候选的完整对照。

    decision（自动建议，不替你做提交决定）：
      keep_for_official  代表性条件下，每个条件胜轮都过半，且正确性日志逐格通过
      discard            出现 FAIL，或代表性条件全部 0 胜
      retest             其余（条件一胜一负、轮数不足、日志缺项）——先换顺序或种子做一次能区分原因的复测
    """
    _require(min(cases, groups) > 0 and conditions and len(set(conditions)) == len(conditions),
             "expected positive counts and distinct input conditions")
    decision_conditions = list(decision_conditions or conditions)
    _require(set(decision_conditions) <= set(conditions), "decision conditions must be among the measured conditions")
    cells = load_cells(raw)
    expected = {(c, g, i) for c in conditions for g in range(1, groups + 1) for i in range(cases)}
    _require(cells.keys() == expected, "timings do not cover the planned conditions, groups and cases")
    passed = {(c, int(g), int(i) - 1) for c, g, i, n, k in _PASS.findall(log)
              if int(n) == 2 and (samples is None or int(k) == samples)}
    valid = passed == expected and not _FAILED.search(log)

    results: dict = {}
    for condition in conditions:
        totals, per_case = [], defaultdict(list)
        for group in range(1, groups + 1):
            before, after = [], []
            for case in range(cases):
                pair = cells[condition, group, case]
                _require(pair.keys() == {"baseline", "contender"}, "need exactly baseline and contender")
                _require(pair["baseline"].keys() == pair["contender"].keys(), "baseline and contender samples differ")
                before.append(median(pair["baseline"].values()))
                after.append(median(pair["contender"].values()))
                per_case[case].append(before[-1] - after[-1])
            base, trial = math.fsum(before), math.fsum(after)
            totals.append({"group": group, "baseline_us": base, "contender_us": trial, "saved_us": base - trial})
        stats = spread_stats([r["saved_us"] for r in totals])
        per_case_saved = [median(per_case[i]) for i in range(cases)]
        results[condition] = {
            "baseline_us": median(r["baseline_us"] for r in totals),
            "contender_us": median(r["contender_us"] for r in totals),
            **stats,
            "rounds": totals,
            "per_case_saved_us": per_case_saved,
            "largest_case_regression": worst_case(per_case_saved),
        }
    wins = [results[c]["wins"] for c in decision_conditions]
    if _FAILED.search(log):
        decision = "discard"
    elif not valid or groups < 2:
        decision = "retest"
    elif all(w > groups / 2 for w in wins):
        decision = "keep_for_official"
    elif all(w == 0 for w in wins):
        decision = "discard"
    else:
        decision = "retest"
    return {"aggregation": "sum_of_per_case_medians_us", "cases": cases, "groups": groups,
            "conditions": results, "decision_conditions": decision_conditions,
            "checks_passed": bool(valid), "decision": decision}


def condition_split(report: dict) -> list[str]:
    """各条件的节省量符号不一致时给出提示：这正是需要一次官网试投来裁决条件的情形。"""
    signs = {name: (1 if row["median_saved_us"] > 0 else -1 if row["median_saved_us"] < 0 else 0)
             for name, row in report["conditions"].items()}
    if len({s for s in signs.values() if s}) <= 1:
        return []
    better = [n for n, s in signs.items() if s > 0]
    worse = [n for n, s in signs.items() if s < 0]
    return [f"条件分歧：{', '.join(better)} 更快，{', '.join(worse)} 更慢。先写下哪种条件更接近评测的预测与相反证据，"
            "再决定是否试投一次官网来裁决。"]


def screen(raw: bytes, *, limit: int = 3, baseline: str = "baseline") -> dict:
    """初筛：每个用例只比较它实际跑过的变体，与同轮基线相比，按节省量中位数排序取前 limit 个。"""
    _require(limit > 0, "limit must be positive")
    cases: dict = defaultdict(list)
    for (condition, group, case), variants in load_cells(raw).items():
        _require(baseline in variants, f"no baseline for case {case}, {condition}, group {group}")
        cases[case].append((condition, variants))
    shortlist = {}
    for case, batches in sorted(cases.items()):
        names = set.intersection(*(set(v) for _, v in batches)) - {baseline}
        options = []
        for name in sorted(names):
            gains: dict = defaultdict(list)
            for condition, variants in batches:
                base, trial = variants[baseline], variants[name]
                if base.keys() != trial.keys():
                    break
                gains[condition].append(median(base.values()) - median(trial.values()))
            else:
                by_condition = {c: median(v) for c, v in gains.items()}
                saving = median(by_condition.values())
                if saving > 0:
                    options.append({"candidate": name, "median_saved_us": saving, "by_condition_us": by_condition})
        options.sort(key=lambda o: (-o["median_saved_us"], o["candidate"]))
        shortlist[case] = options[:limit]
    return {"stage": "screen", "baseline": baseline, "per_case": shortlist}


def verify_source_hashes(log: str, baseline_sha: str, candidate_sha: str) -> dict:
    """日志里的 BASELINE_SHA256 / CANDIDATE_SHA256 必须与你声称提交的源码哈希一致。"""
    found = {role: set(re.findall(rf"^{role.upper()}_SHA256 ([0-9a-f]{{64}})$", log, re.M))
             for role in ("baseline", "candidate")}
    expected = {"baseline": baseline_sha, "candidate": candidate_sha}
    for role, hashes in found.items():
        _require(hashes, f"missing {role.upper()}_SHA256 line in the log")
        _require(hashes == {expected[role]}, f"{role} source hash mismatch")
    return {"baseline_sha256": baseline_sha, "candidate_sha256": candidate_sha}


def summarize_pairs(baseline_us: list[float], candidate_us: list[float]) -> dict:
    """已有的 B-A-A-B 总时间样本（两对）直接套用同一套统计，不新增 GPU 测量。"""
    _require(len(baseline_us) == len(candidate_us) and baseline_us, "need equally many baseline and candidate totals")
    return spread_stats([a - b for a, b in zip(baseline_us, candidate_us)])
