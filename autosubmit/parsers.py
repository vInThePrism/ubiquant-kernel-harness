"""平台页面文本的纯函数解析器（不依赖浏览器，便于单测）。

输入是页面 innerText（Playwright `page.inner_text("main")` 或面板 innerText），
输出是 dict。所有时间统一换算为微秒（us）。
"""
from __future__ import annotations

import re
from typing import Any

# 平台（Tensara 系）的状态显示名 → 规范名
STATUS_MAP = {
    "accepted": "ACCEPTED",
    "wrong answer": "WRONG_ANSWER",
    "compile error": "COMPILE_ERROR",
    "runtime error": "RUNTIME_ERROR",
    "time limit exceeded": "TIME_LIMIT_EXCEEDED",
    "memory limit exceeded": "MEMORY_LIMIT_EXCEEDED",
    "error": "ERROR",
    "passed": "PASSED",
    "failed": "FAILED",
    "checking": "CHECKING",
    "benchmarking": "BENCHMARKING",
    "compiling": "COMPILING",
    "in queue": "IN_QUEUE",
}
TERMINAL = {
    "ACCEPTED", "WRONG_ANSWER", "COMPILE_ERROR", "RUNTIME_ERROR",
    "TIME_LIMIT_EXCEEDED", "MEMORY_LIMIT_EXCEEDED", "ERROR", "PASSED", "FAILED",
}
IN_PROGRESS_MARKERS = ("EVALUATION_IN_PROGRESS",)

_UNIT_TO_US = {"ns": 1e-3, "μs": 1.0, "µs": 1.0, "us": 1.0, "ms": 1e3, "s": 1e6}
_TIME_RE = r"([0-9]+(?:\.[0-9]+)?)\s*(ns|μs|µs|us|ms|s)\b"


def to_us(value: str, unit: str) -> float:
    return float(value) * _UNIT_TO_US[unit]


def _norm(text: str) -> str:
    # 统一空白；保留换行用于按行解析
    return text.replace("​", "").replace("\xa0", " ")


def detect_status(text: str) -> str | None:
    """返回文本中最先出现的状态（按出现位置）。"""
    t = _norm(text)
    for marker in IN_PROGRESS_MARKERS:
        if marker in t:
            return "EVALUATION_IN_PROGRESS"
    best: tuple[int, str] | None = None
    for disp, canon in STATUS_MAP.items():
        # 整行或独立词匹配，避免 "Error" 命中 "Errors" 筛选标签等
        m = re.search(rf"(?im)^\s*{re.escape(disp)}\s*$", t)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), canon)
    return best[1] if best else None


def parse_submission_detail(text: str) -> dict[str, Any]:
    """解析 /submissions/<id> 详情页文本。"""
    t = _norm(text)
    out: dict[str, Any] = {"status": detect_status(t)}

    m = re.search(r"Test cases passed\s*\n?\s*(\d+)\s*/\s*(\d+)", t)
    if m:
        out["tests_passed"], out["tests_total"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"Total GPU time\s*\n?\s*" + _TIME_RE, t)
    if m:
        out["total_us"] = to_us(m.group(1), m.group(2))
    m = re.search(r"Contest points\s*\n?\s*([0-9]+(?:\.[0-9]+)?)", t)
    if m:
        out["points"] = float(m.group(1))
    m = re.search(r"Evaluation time\s*\n?\s*(\d+):(\d+)\s*of\s*(\d+):(\d+)", t)
    if m:
        out["eval_seconds"] = int(m.group(1)) * 60 + int(m.group(2))
    m = re.search(r"Submitted by\s*\n?\s*@?(\S+)\s*\n?\s*·?\s*([0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:.]+)", t)
    if m:
        out["user"], out["submitted_at_beijing"] = m.group(1), m.group(2)

    if out["status"] == "COMPILE_ERROR":
        before_code = t.split("Submitted code", 1)[0]
        message = re.search(r"(?ims)^\s*(?:Standard error|Compiler (?:output|log)|Compilation (?:output|log))\s*\n(.+)", before_code)
        if message:
            out["reason"] = message[1].strip()[-4000:]
        else:
            messages = [line.strip() for line in before_code.splitlines()
                        if re.search(r"(?:error[^:]{0,24}:|ptxas fatal|nvcc fatal)", line, re.I)]
            if messages:
                out["reason"] = "\n".join(messages)[:4000]

    cases = []
    bm = re.search(r"Benchmark results(.*?)(Submitted code|Copy code|$)", t, re.S)
    if bm:
        for line in bm.group(1).splitlines():
            line = line.strip()
            if not line or line.upper().startswith("TEST CASE"):
                continue
            mm = re.match(r"(.+?)\s+" + _TIME_RE + r"\s*$", line)
            if mm:
                cases.append({"name": mm.group(1).strip(), "runtime_us": to_us(mm.group(2), mm.group(3))})
    out["cases"] = cases
    if "total_us" not in out and cases:
        out["total_us"] = sum(c["runtime_us"] for c in cases)
    return out


def parse_list_language(text: str) -> str | None:
    """列表项里的语言（"CUDA C++" / "CuTe DSL"）。看不出时返回 None。"""
    t = text.lower()
    if "cute" in t:
        return "cute"
    if "cuda" in t:
        return "cuda"
    return None


def parse_submission_list_item(text: str) -> dict[str, Any]:
    """解析 My submissions 列表中的一项。"""
    t = " ".join(_norm(text).split())
    out: dict[str, Any] = {}
    m = re.match(r"(Accepted|Wrong Answer|Compile Error|Runtime Error|Time Limit Exceeded|Memory Limit Exceeded|Error)\b", t)
    if m:
        out["status"] = STATUS_MAP[m.group(1).lower()]
    m = re.search(r"([0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8})", t)
    if m:
        out["submitted_at_beijing"] = m.group(1)
    m = re.search(r"Total GPU time\s+" + _TIME_RE, t)
    if m:
        out["total_us"] = to_us(m.group(1), m.group(2))
    m = re.search(r"Contest points\s+([0-9.]+)", t)
    if m:
        out["points"] = float(m.group(1))
    return out


_RUN_SECTIONS = ("Input", "Your output", "Expected output", "Diff", "Standard output", "Standard error")


def parse_run_panel(text: str) -> dict[str, Any]:
    """解析 "Sample run" 面板文本：状态、耗时、各小节内容（stdout 等）。"""
    t = _norm(text)
    out: dict[str, Any] = {"status": detect_status(t)}
    m = re.search(r"Evaluated in\s*(\d+):(\d+)\s*of\s*(\d+):(\d+)", t)
    if m:
        out["eval_seconds"] = int(m.group(1)) * 60 + int(m.group(2))
    # 按小节标题（独占一行）切分
    pattern = r"(?m)^\s*(" + "|".join(re.escape(s) for s in _RUN_SECTIONS) + r")\s*$"
    parts = re.split(pattern, t)
    sections: dict[str, str] = {}
    for i in range(1, len(parts) - 1, 2):
        sections[parts[i]] = parts[i + 1].strip("\n")
    out["sections"] = sections
    out["stdout"] = sections.get("Standard output", "")
    out["stderr"] = sections.get("Standard error", "")
    return out


def parse_submission_id(url_or_href: str) -> str | None:
    m = re.search(r"/submissions/([A-Za-z0-9_-]+)", url_or_href or "")
    return m.group(1) if m else None


def parse_problem_url(url: str) -> tuple[str, str]:
    """`.../contests/<contest>/problems/<slug>` → (contest, slug)。"""
    m = re.search(r"/contests/([A-Za-z0-9_.-]+)/problems/([A-Za-z0-9_.-]+)", url)
    if not m:
        raise ValueError(f"不是题目网址：{url}")
    return m.group(1), m.group(2)


def parse_base_score(text: str) -> float | None:
    """从题面文本里找基础分；找不到返回 None（由 agent 根据题面补全）。"""
    for pat in (r"(?:基础分|基本分|满分|Base score|base score|Points?)\s*[:：]?\s*(\d{3,5})",
                r"(\d{3,5})\s*(?:分|points?\b|pts\b)"):
        m = re.search(pat, text)
        if m:
            return float(m.group(1))
    return None
