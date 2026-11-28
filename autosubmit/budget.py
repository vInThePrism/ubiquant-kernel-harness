"""提交名额硬上限（稳定层强制执行，实现层改什么都绕不过）。

上限文件 archive/autosubmit_limits.json 由一键模式写入：
  {"contest": "...", "total": 100, "per_problem": {"slug": 34}, "session_start": 12}
已用次数一律从 archive/platform_results.jsonl 里 cmd=submit 的行统计（含出错的行，宁可少用不可超用）。
没有上限文件、或比赛名不匹配时不设限（手动单次提交照旧可用）。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .platform import DEFAULT_LOG, REPO_ROOT

LIMITS = Path(os.environ.get("AUTOSUBMIT_LIMITS", REPO_ROOT / "archive" / "autosubmit_limits.json"))
HARNESS_ERROR_STOP = 3


def submit_rows(contest: str, log: Path = DEFAULT_LOG) -> list[dict]:
    if not log.exists():
        return []
    rows = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("contest") == contest and r.get("cmd") == "submit":
            rows.append(r)
    return rows


def used(contest: str, problem: str | None = None, log: Path = DEFAULT_LOG) -> int:
    return sum(1 for r in submit_rows(contest, log) if problem is None or r.get("problem") == problem)


def read_limits(path: Path = LIMITS) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def write_limits(limits: dict, path: Path = LIMITS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(limits, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def prior_result(contest: str, problem: str, code_sha: str, log: Path = DEFAULT_LOG) -> dict | None:
    """同一比赛同一题同一源码（sha 前缀）已有确定的评测结果则返回它；网页出错的不算。"""
    for r in reversed(submit_rows(contest, log)):
        if r.get("problem") == problem and r.get("code_sha256") == code_sha and \
                r.get("status") not in ("HARNESS_ERROR", "LINT_ERROR", "BUDGET_EXHAUSTED", "CANCELLED", None):
            return r
    return None


def determined_results(contest: str, problem: str, code_sha: str, log: Path = DEFAULT_LOG) -> list[dict]:
    """同一源码已有的确定评测结果（网页出错、被拒、取消的不算），按时间顺序。"""
    return [r for r in submit_rows(contest, log)
            if r.get("problem") == problem and r.get("code_sha256") == code_sha and not r.get("cached")
            and r.get("status") not in ("HARNESS_ERROR", "LINT_ERROR", "BUDGET_EXHAUSTED", "CANCELLED", None)]


def repeat_refusal(contest: str, problem: str, code_sha: str, limit: int, log: Path = DEFAULT_LOG) -> str | None:
    """同源码复测（ForgeKernel 的 repeat_candidate）：只复测已 ACCEPTED 的源码，且该源码的确定结果少于 limit 次。
    返回拒绝原因；None 表示允许再交一次（仍要过 refusal 的名额检查）。"""
    done = determined_results(contest, problem, code_sha, log)
    if not done:
        return None
    if any(r.get("status") != "ACCEPTED" for r in done):
        return "该源码有非 ACCEPTED 的结果，不复测"
    if len(done) >= limit:
        return f"该源码已正式评测 {len(done)} 次（复测上限 {limit}）"
    return None


def refusal(contest: str, problem: str, log: Path = DEFAULT_LOG, path: Path = LIMITS) -> str | None:
    """返回拒绝原因；None 表示可以提交。调用方必须持有评测锁。"""
    lim = read_limits(path)
    if lim.get("contest") != contest:
        return None
    rows = submit_rows(contest, log)
    if lim.get("total") is not None and len(rows) >= lim["total"]:
        return f"整场名额已用完（{len(rows)}/{lim['total']}）"
    cap = (lim.get("per_problem") or {}).get(problem)
    mine = sum(1 for r in rows if r.get("problem") == problem)
    if cap is not None and mine >= cap:
        return f"{problem} 本轮分到的名额已用完（{mine}/{cap}）"
    recent = [r.get("status") for r in rows[lim.get("session_start", 0):]][-HARNESS_ERROR_STOP:]
    if len(recent) == HARNESS_ERROR_STOP and all(s == "HARNESS_ERROR" for s in recent):
        return f"连续 {HARNESS_ERROR_STOP} 次网页自动化出错，暂停提交（页面改版或登录过期？）"
    return None
