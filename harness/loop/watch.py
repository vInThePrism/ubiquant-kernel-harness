"""看进度面板：python -m harness.loop.watch（双击「看进度.command」）。

每 2 秒刷新：每道题当前在做什么、这一步已经多久、agent 日志是否还在增长、
正在运行的 agent 会话用了多少 token、今天累计 token、当前最好成绩与提交次数。
只读文件，不调用任何模型，不占 token。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

from . import progress

REPO = progress.REPO


def ago(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def best_and_used(slug: str, contest: str | None) -> tuple[str, str]:
    try:
        from autosubmit.budget import submit_rows
        rows = [r for r in submit_rows(contest, REPO / "archive/platform_results.jsonl") if r.get("problem") == slug] \
            if contest else []
    except Exception:  # noqa: BLE001
        rows = []
    ok = [r["total_us"] for r in rows if r.get("status") == "ACCEPTED" and r.get("total_us")]
    official = REPO / "problems" / slug / "official_baseline.json"
    try:
        ok.append(json.loads(official.read_text())["total_us"])
    except (OSError, ValueError, KeyError):
        pass
    return (f"{min(ok):.1f} μs" if ok else "—"), str(len(rows))


def contest_of(slug: str) -> str | None:
    try:
        import tomllib
        return tomllib.loads((REPO / "problems" / slug / "problem.toml").read_text()).get("contest")
    except Exception:  # noqa: BLE001
        return None


def render() -> str:
    now = time.time()
    midnight = dt.datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    lines = [f"九坤双轨 · 实时进度   {time.strftime('%H:%M:%S')}   （Ctrl-C 退出面板，不影响搜索）", ""]
    files = sorted(progress.STATUS.glob("*.json")) if progress.STATUS.is_dir() else []
    live_total: dict = {}
    if not files:
        lines.append("还没有进度记录：搜索启动后几秒内出现。")
    for path in files:
        try:
            st = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        slug = st.get("slug", path.stem)
        running = alive(st.get("pid"))
        phase = st.get("phase", "?") if running else f"已停止（最后：{st.get('phase', '?')}）"
        since = ago(now - st.get("phase_since", now))
        best, used = best_and_used(slug, contest_of(slug))
        lines.append(f"■ {slug:<14} {phase}  ·  {since}")
        lines.append(f"    最好 {best} · 已提交 {used} 次 · 本轮 {st.get('round', '—')}"
                     f" · 上一轮 {st.get('last_decision', '—')}")
        session = st.get("session") if running else None
        if session:
            log = Path(session.get("log", ""))
            try:
                size, quiet = log.stat().st_size, now - log.stat().st_mtime
            except OSError:
                size, quiet = 0, now - session.get("since", now)
            got = progress.usage(session["agent"], log, session.get("workdir")) or {}
            if got.get("total"):
                live_total[session["agent"]] = live_total.get(session["agent"], 0) + got["total"]
            state = "输出中" if quiet < 30 else f"{ago(quiet)} 没有新输出（可能在思考或等工具）"
            lines.append(f"    {session['agent']} 会话 {ago(now - session.get('since', now))} · "
                         f"日志 {size // 1024} KB，{state} · token {progress.fmt_tokens(got.get('total'))}")
        lines.append("")
    done_today = progress.totals(midnight)
    agents = sorted(set(done_today) | set(live_total))
    if agents:
        lines.append("今日 token（已结束会话 + 正在运行）：" + "，".join(
            f"{a} {progress.fmt_tokens(done_today.get(a, 0) + live_total.get(a, 0))}" for a in agents))
    else:
        lines.append("今日 token：还没有结束的会话")
    lines.append("claude 的 token 读自 ~/.claude/projects，codex 的读自 ~/.codex/sessions；读不到时显示 —")
    return "\n".join(lines)


def main() -> int:
    once = "--once" in sys.argv
    try:
        while True:
            text = render()
            if once:
                print(text)
                return 0
            sys.stdout.write("\033[2J\033[H" + text + "\n")
            sys.stdout.flush()
            time.sleep(2)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
