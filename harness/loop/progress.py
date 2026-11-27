"""实时进度与 token 计数。

驱动在每个阶段调用 set_phase：
- 写 logs/status/<slug>.json（看进度面板读它）；
- 往 stdout 打一行 {"progress": ...}，一键窗口里实时显示。
agent 会话结束时 record_session 把这次用掉的 token 追加到 logs/status/tokens.jsonl。

token 来源（都在你的 Mac 上，零额外调用）：
- codex：日志头里的 session id → ~/.codex/sessions/**/rollout-*<id>.jsonl 的 token_count 事件；
  退路是日志末尾的 "tokens used N"。
- claude：会话工作目录 → ~/.claude/projects/<目录名编码>/*.jsonl 里每条 assistant 消息的 usage。
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STATUS = REPO / "logs" / "status"
_current: dict = {"slug": None}


def bind(slug: str) -> None:
    """本进程正在搜索的题（每道题一个驱动进程）。"""
    _current["slug"] = slug


def _path(slug: str) -> Path:
    return STATUS / f"{slug}.json"


def read(slug: str) -> dict:
    try:
        return json.loads(_path(slug).read_text())
    except (OSError, ValueError):
        return {}


def update(slug: str | None = None, **info) -> dict:
    slug = slug or _current["slug"]
    if not slug:
        return {}
    data = {**read(slug), **info, "slug": slug, "updated": time.time(), "pid": os.getpid()}
    STATUS.mkdir(parents=True, exist_ok=True)
    tmp = _path(slug).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    os.replace(tmp, _path(slug))
    return data


def set_phase(phase: str, slug: str | None = None, quiet: bool = False, **info) -> None:
    slug = slug or _current["slug"]
    if not slug:
        return
    update(slug, phase=phase, phase_since=time.time(), **info)
    if not quiet:
        print(json.dumps({"progress": slug, "phase": phase}, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- token usage
def _codex_usage(log: Path) -> dict | None:
    try:
        head = log.read_text(errors="ignore")
    except OSError:
        return None
    sid = re.search(r"session id:\s*([0-9a-f-]{16,})", head)
    if sid:
        root = Path.home() / ".codex" / "sessions"
        files = sorted(root.glob(f"**/*{sid[1]}*.jsonl"), key=lambda p: p.stat().st_mtime) if root.is_dir() else []
        for path in reversed(files):
            last = None
            try:
                for line in path.read_text(errors="ignore").splitlines():
                    if '"token_count"' in line:
                        last = line
            except OSError:
                continue
            if last:
                try:
                    payload = json.loads(last).get("payload", {})
                    usage = (payload.get("info") or {}).get("total_token_usage") or {}
                    total = usage.get("total_tokens")
                    if total:
                        return {"total": int(total), "input": usage.get("input_tokens", 0),
                                "cached": usage.get("cached_input_tokens", 0),
                                "output": usage.get("output_tokens", 0), "live": True}
                except (ValueError, AttributeError):
                    pass
    final = re.findall(r"tokens used\s*\n?\s*([\d,]+)", head)
    if final:
        return {"total": int(final[-1].replace(",", "")), "live": False}
    return None


def _claude_project_dirs(workdir: str) -> list[Path]:
    root = Path.home() / ".claude" / "projects"
    if not root.is_dir() or not workdir:
        return []
    names = {re.sub(r"[^A-Za-z0-9]", "-", p) for p in {workdir, os.path.realpath(workdir)}}
    found = [root / n for n in names if (root / n).is_dir()]
    if not found:
        tail = re.sub(r"[^A-Za-z0-9]", "-", Path(workdir).name)
        found = [p for p in root.glob(f"*{tail}") if p.is_dir()]
    return found


def _claude_usage(workdir: str) -> dict | None:
    messages = {}
    for folder in _claude_project_dirs(workdir):
        for path in folder.glob("*.jsonl"):
            try:
                lines = path.read_text(errors="ignore").splitlines()
            except OSError:
                continue
            for line in lines:
                if '"usage"' not in line:
                    continue
                try:
                    msg = json.loads(line).get("message") or {}
                except ValueError:
                    continue
                usage = msg.get("usage")
                if isinstance(usage, dict):
                    messages[msg.get("id") or len(messages)] = usage
    if not messages:
        return None
    sums = {"input": 0, "cached": 0, "output": 0}
    for usage in messages.values():
        sums["input"] += usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
        sums["cached"] += usage.get("cache_read_input_tokens", 0)
        sums["output"] += usage.get("output_tokens", 0)
    return {**sums, "total": sums["input"] + sums["cached"] + sums["output"], "live": True}


def usage(agent: str, log: Path | str | None, workdir: str | None) -> dict | None:
    """一次 agent 会话目前用掉的 token；读不到返回 None。"""
    try:
        if agent.startswith("codex") and log:
            return _codex_usage(Path(log))
        if agent.startswith("claude") and workdir:
            return _claude_usage(workdir)
    except Exception:  # noqa: BLE001 —— 统计失败不能影响搜索
        return None
    return None


def agent_name(cmd: list[str]) -> str:
    return Path(cmd[0]).name if cmd else "?"


def session_started(cmd, log: Path, workdir: Path) -> None:
    if _current["slug"]:
        update(session={"agent": agent_name(cmd), "log": str(log), "workdir": str(workdir), "since": time.time()})


def record_session(cmd, log: Path, workdir: Path, rc: int) -> None:
    slug = _current["slug"]
    if not slug:   # 只统计搜索驱动里的会话（测试、种子脚本不记）
        return
    agent = agent_name(cmd)
    got = usage(agent, log, str(workdir)) or {}
    row = {"ts": time.time(), "slug": slug, "agent": agent, "log": str(log), "rc": rc, **got}
    try:
        STATUS.mkdir(parents=True, exist_ok=True)
        with (STATUS / "tokens.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        pass
    if slug:
        update(slug, session=None)
        if got.get("total"):
            print(json.dumps({"progress": slug, "tokens": got["total"], "agent": agent}), flush=True)


def totals(since: float = 0) -> dict:
    """各 agent 已结束会话的 token 合计。"""
    out: dict = {}
    try:
        lines = (STATUS / "tokens.jsonl").read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("ts", 0) >= since and row.get("total"):
            out[row["agent"]] = out.get(row["agent"], 0) + row["total"]
    return out


def fmt_tokens(n) -> str:
    if not n:
        return "—"
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


if __name__ == "__main__":  # 调试：python -m harness.loop.progress <codex 日志>
    print(usage("codex", sys.argv[1], None))
