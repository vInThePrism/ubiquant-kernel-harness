"""一键全自动：python -m autosubmit auto <比赛或题目网址> [--budget 100]（稳定层，见 CONTRACT.md）

1. 打开浏览器确认已登录（没登录就等你在窗口里登录，登录完自动继续）；
2. 从比赛页/题目页找出本场全部题目，抓题面与起始代码；
3. 让 agent 为每道新题写 notes.md 和正确优先的种子解（并行）；
4. 每道题一个搜索驱动并行跑：agent 并行写代码，平台评测经全局锁串行；
   全场共用 --budget 次提交，按未完成题目平均分配，某题达到 1.5 倍封顶或卡住后把名额让给其他题；
5. 状态表写到 archive/auto_status.md，刷新最好成绩时弹 macOS 通知。

可以随时关掉再双击启动：已有成绩不重测（不花名额），已用名额从 archive/platform_results.jsonl 统计。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

from . import budget as quota, hooks
from .platform import REPO_ROOT as REPO, DEFAULT_LOG as RESULTS
STATUS = REPO / "archive" / "auto_status.md"
LOGS = REPO / "logs"
PRINT_LOCK = threading.Lock()


def say(msg: str) -> None:
    with PRINT_LOCK:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def notify(title: str, msg: str) -> None:
    if sys.platform == "darwin" and shutil.which("osascript"):
        safe = msg.replace('"', "'")
        subprocess.run(["osascript", "-e", f'display notification "{safe}" with title "{title}"'],
                       capture_output=True)


def parse_url(url: str) -> tuple[str, str | None]:
    m = re.search(r"/contests/([A-Za-z0-9_.-]+)(?:/problems/([A-Za-z0-9_.-]+))?", url)
    if not m:
        raise SystemExit(f"看不懂这个网址：{url}（需要 .../contests/<比赛>[/problems/<题目>]）")
    return m.group(1), m.group(2)


def pick_agents(choice: str) -> str:
    if choice != "auto":
        return choice
    have = [a for a in ("codex", "claude") if shutil.which(a)]
    if not have:
        raise SystemExit("没找到 codex 或 claude 命令行。先安装并登录其中一个（npm i -g @openai/codex 或 Claude Code）。")
    # 装了几个就用几个：codex 在前；某个额度用完时实现层自动只用剩下的（2026-11-25 codex 额度耗尽后整场停摆）
    return ",".join(have)


_HEALTH: dict[str, bool] = {}


def agent_ok(name: str) -> bool:
    """命令行装了且登录有效（claude 的 OAuth 过期时 -p 会直接失败）。结果缓存。"""
    if name not in _HEALTH:
        ok = bool(shutil.which(name))
        if ok and name == "claude":
            try:
                r = subprocess.run(["claude", "-p", "reply with the single word OK"], capture_output=True,
                                   text=True, timeout=120)
                ok = r.returncode == 0 and "auth" not in (r.stdout + r.stderr).lower()
            except (OSError, subprocess.TimeoutExpired):
                ok = False
            if not ok:
                say("⚠ claude 命令行登录已失效：先用 codex 顶替。修复：终端运行 claude，输入 /login 重新登录，然后重新双击。")
        _HEALTH[name] = ok
    return _HEALTH[name]


def teacher(agents: list[str]) -> str:
    """设计类工作（找参考、teacher、反思）优先用 claude；不可用就用搜索 agent。"""
    return "claude" if agent_ok("claude") else agents[0]


# ---------- 名额与成绩（都从平台日志算，重启不丢） ----------

def platform_rows(contest: str) -> list[dict]:
    return quota.submit_rows(contest, RESULTS)


def used(contest: str, slug: str | None = None) -> int:
    return quota.used(contest, slug, RESULTS)


def best(contest: str, slug: str) -> dict:
    ok = [r for r in platform_rows(contest) if r.get("problem") == slug and r.get("status") == "ACCEPTED"
          and r.get("total_us")]
    if not ok:
        return {}
    r = min(ok, key=lambda r: r["total_us"])
    return {"total_us": r["total_us"], "points": max((x.get("points") or 0) for x in ok), "url": r.get("url")}


def problem_cfg(slug: str) -> dict:
    f = REPO / "problems" / slug / "problem.toml"
    return tomllib.loads(f.read_text()) if f.exists() else {}


def target_us(slug: str) -> float | None:
    t = problem_cfg(slug).get("t_std_ms")
    return t * 1000 / 1.5 if t else None  # 分数 min(1.5, T_std/T)：再快也不加分


# ---------- 阶段 1：登录、找题、抓题面 ----------

def discover_and_fetch(contest: str, hint: str | None, lang: str, only: list[str] | None) -> list[str]:
    from .cli import fetch_to_repo
    from .platform import PlatformExecutor
    say("打开浏览器检查登录状态……")
    with PlatformExecutor(headless=False) as ex:
        user = ex.wait_login(contest, say=say)
        say(f"已登录：{user}")
        slugs = ex.list_problems(contest, hint)
        if only:
            slugs = [s for s in slugs if s in only]
        if not slugs:
            raise SystemExit("比赛页里没找到题目链接：确认比赛已开始，或直接给题目网址。")
        say(f"本场题目：{', '.join(slugs)}")
        for slug in slugs:
            spec = REPO / "problems" / slug / "spec" / "problem.md"
            stale = problem_cfg(slug).get("contest") not in (None, contest)
            if spec.exists() and spec.stat().st_size > 200 and not stale:
                continue
            info = fetch_to_repo(contest, slug, lang, ex.profile_dir, False, REPO, ex=ex)
            say(f"抓取题面 {slug}：{info['statement_chars']} 字，起始代码 {info['starter_lines']} 行")
    return slugs


# ---------- 阶段 2：并行写种子解 ----------

def needs_seed(contest: str, slug: str) -> bool:
    cfg = problem_cfg(slug)
    sol = cfg.get("solution")
    return not sol or not (REPO / sol).exists() or cfg.get("contest") != contest


def seed_all(contest: str, slugs: list[str], agents: list[str], lang: str) -> list[str]:
    todo = [s for s in slugs if needs_seed(contest, s)]
    if not todo:
        return slugs
    say(f"agent 正在为 {', '.join(todo)} 写题目笔记和种子解（并行，每题几分钟）……")
    failed: list[str] = []

    def work(slug: str) -> None:
        url = f"https://competition.iquestlab.com/contests/{contest}/problems/{slug}"
        for agent in [a for a in agents if agent_ok(a)] + [a for a in ("codex", "claude") if a not in agents and agent_ok(a)]:
            log = LOGS / f"auto-seed-{slug}-{agent}.log"
            cmd = hooks.command("seed", url=url, contest=contest, slug=slug, agent=agent, teacher=teacher(agents),
                                lang=lang)
            env = dict(os.environ, IQUEST_HEADLESS=os.environ.get("IQUEST_HEADLESS", "1"))
            with log.open("w") as f:
                rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
            sol = problem_cfg(slug).get("solution")
            if rc == 0 and not (sol and (REPO / sol).exists()):
                rc = 1  # 契约：seed 成功必须留下 problem.toml 指向的解文件
            if rc == 0:
                say(f"✓ {slug} 种子解就绪（{agent}）")
                return
            say(f"✗ {slug} 种子解失败（{agent}，日志 {log.relative_to(REPO)}），换一个 agent 再试")
        failed.append(slug)

    threads = [threading.Thread(target=work, args=(s,)) for s in todo]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        say(f"以下题目没能生成种子解，先跳过：{', '.join(failed)}")
    return [s for s in slugs if s not in failed]


# ---------- 阶段 3：多题并行搜索 + 共享名额 ----------

class Runner:
    def __init__(self, contest, slugs, budget, agents, rounds, parallel, lang, per_problem=None):
        self.per_problem = per_problem
        if per_problem:  # 每题封顶 N 次：整场上限不超过 N × 题数
            budget = min(budget, per_problem * len(slugs))
        self.contest, self.slugs, self.budget = contest, slugs, budget
        self.agents, self.rounds, self.parallel, self.lang = agents, rounds, parallel, lang
        self.procs: dict[str, tuple[subprocess.Popen, int, int]] = {}  # slug -> (proc, allowance, used_at_start)
        self.done: dict[str, str] = {}
        self.idle_launches: dict[str, int] = {s: 0 for s in slugs}
        self.crashes: dict[str, int] = {s: 0 for s in slugs}
        self.cooldown: dict[str, float] = {}
        self.phase_announced = 1
        self.best_seen = {s: best(contest, s).get("total_us") for s in slugs}
        self.start_rows = len(platform_rows(contest))
        self.limits = {"contest": contest, "total": budget,
                       "per_problem": {s: used(contest, s) for s in slugs}, "session_start": self.start_rows}
        quota.write_limits(self.limits)

    def outstanding(self) -> int:
        return sum(max(0, allow - (used(self.contest, s) - start)) for s, (_, allow, start) in self.procs.items())

    def available(self) -> int:
        return self.budget - used(self.contest) - self.outstanding()

    def reached(self, slug: str) -> bool:
        t, b = target_us(slug), best(self.contest, slug).get("total_us")
        return bool(t and b and b <= t)

    # ---------- 两阶段：先把每道题做到满分（1500），再一起往更快搜 ----------
    def phase1(self) -> bool:
        """还有题没满分（且没被放弃）就是第一阶段。"""
        return any(not self.reached(s) for s in self.slugs if s not in self.done)

    def cap(self, slug: str) -> int | None:
        """本题当前可用的提交上限。第一阶段：满分题暂停，它们剩下的名额平均分给没满分的题。"""
        if not self.per_problem:
            return None
        if not self.phase1():
            return self.per_problem
        if self.reached(slug):
            return used(self.contest, slug)  # 暂停：不再分配
        lagging = [s for s in self.slugs if s not in self.done and not self.reached(s)]
        spare = sum(max(0, self.per_problem - used(self.contest, s)) for s in self.slugs
                    if s not in lagging)
        return self.per_problem + spare // max(1, len(lagging))

    def launch(self, slug: str, allowance: int) -> None:
        t = target_us(slug) if self.phase1() else None  # 第一阶段到满分即停；第二阶段不设目标
        start = used(self.contest, slug)
        self.limits["per_problem"][slug] = start + allowance  # 稳定层硬上限：实现层多交也会被拒
        quota.write_limits(self.limits)
        cmd = hooks.command("search", contest=self.contest, slug=slug, agents=",".join(self.agents),
                            agent=self.agents[0], teacher=teacher(self.agents), lang=self.lang, rounds=self.rounds, allowance=allowance,
                            target_us=f"{t:.3f}" if t else None)
        log = (LOGS / f"auto-{slug}.log").open("a")
        env = dict(os.environ, IQUEST_HEADLESS=os.environ.get("IQUEST_HEADLESS", "1"), PYTHONUNBUFFERED="1")
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=log, text=True, env=env,
                                start_new_session=True)
        self.procs[slug] = (proc, allowance, start)
        threading.Thread(target=self.pump, args=(slug, proc, log), daemon=True).start()
        say(f"▶ {slug}：开始搜索，本轮分到 {allowance} 次提交")

    def pump(self, slug: str, proc: subprocess.Popen, log) -> None:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "progress" in r:
                if r.get("tokens"):
                    say(f"  {slug} · {r.get('agent')} 本次会话用了 {r['tokens']:,} tokens")
                elif r.get("phase"):
                    say(f"  {slug} · {r['phase']}")
                continue
            if "decision" in r:
                us = r.get("total_us")
                say(f"  {slug} · 已用 {used(self.contest, slug)} 次 · {r.get('agent')} · {r.get('decision')}"
                    f"{f' · {us:.1f} μs' if us else ''} · {(r.get('hypothesis') or '')[:50]}")
            elif "stop" in r or "baseline" in r or "reflect" in r:
                say(f"  {slug} · {json.dumps(r, ensure_ascii=False)[:120]}")
            b = best(self.contest, slug)
            if b.get("total_us") and (self.best_seen[slug] is None or b["total_us"] < self.best_seen[slug]):
                self.best_seen[slug] = b["total_us"]
                say(f"★ {slug} 新最好：{b['total_us']:.1f} μs，{b.get('points')} 分")
                notify("九坤练习赛", f"{slug} 新最好 {b['total_us']:.1f} μs / {b.get('points')} 分")
            self.write_status()

    def reap(self) -> None:
        for slug, (proc, allow, start) in list(self.procs.items()):
            if proc.poll() is None:
                continue
            spent = used(self.contest, slug) - start
            del self.procs[slug]
            if spent == 0 and proc.returncode == 0:  # 只有正常退出却没交出东西才算“卡住”；网页/额度问题不算
                self.idle_launches[slug] += 1
                if self.idle_launches[slug] >= 3:
                    self.done[slug] = f"连续 3 次没交出东西，需要人看 logs/auto-{slug}.log"
            else:
                self.idle_launches[slug] = 0
            if proc.returncode == 0 and spent:
                self.crashes[slug] = 0
            if proc.returncode == 75:  # 实现层报告 agent 额度/登录失效：冷却 15 分钟再试，不算崩溃
                self.cooldown[slug] = time.time() + 900
                say(f"⏸ {slug}：agent 额度用完或登录失效，15 分钟后自动重试（期间不消耗提交）")
            elif proc.returncode not in (0, None) and spent < allow:
                self.crashes[slug] += 1
                # 崩溃后退避（1,2,4…分钟，最多 10 分钟），不要每 10 秒原地重启刷屏；期间可以热修代码
                # 不因崩溃放弃这道题（放弃会让调度误以为“全部满分”进入阶段 2）；退避到 10 分钟一直重试，
                # 实现层热修后自动恢复
                self.cooldown[slug] = time.time() + min(600, 60 * 2 ** (self.crashes[slug] - 1))
                if self.crashes[slug] >= 3:
                    say(f"⚠ {slug}：驱动已连续 {self.crashes[slug]} 次中断，{int(self.cooldown[slug] - time.time()) // 60} 分钟后重试；"
                        f"原因看 logs/auto-{slug}.log 末尾")
            say(f"■ {slug} 本轮结束：用了 {spent}/{allow} 次（退出码 {proc.returncode}）"
                + (f"，标记完成：{self.done[slug]}" if slug in self.done else ""))
            self.write_status()

    def write_status(self) -> None:
        lines = [f"# {self.contest} 自动搜索状态（{time.strftime('%m-%d %H:%M:%S')}）", "",
                 ("阶段 1：先把每道题做到满分 1500，满分题的剩余名额分给其他题" if self.phase1()
                  else "阶段 2：全部满分，继续提速冲排名" if all(self.reached(x) for x in self.slugs)
                  else "阶段 2：未满分的题名额已用完，剩余名额给其他题继续提速"), "",
                 f"已用提交 {used(self.contest)}/{self.budget}", "",
                 "| 题目 | 最好总耗时 μs | 分数 | 满分所需 μs | 已用/可用提交 | 状态 |", "|---|---|---|---|---|---|"]
        for s in self.slugs:
            b, t = best(self.contest, s), target_us(s)
            state = self.done.get(s) or ("搜索中" if s in self.procs else
                                         ("已满分，等其他题满分后再提速" if self.phase1() and self.reached(s) else
                                          (f"等待重试（{time.strftime('%H:%M', time.localtime(self.cooldown[s]))}）"
                                           if self.cooldown.get(s, 0) > time.time() else "排队")))
            lines.append(f"| {s} | {b.get('total_us', '—')} | {b.get('points', '—')} | "
                         f"{f'{t:.1f}' if t else '—'} | {used(self.contest, s)}/{self.cap(s) if self.cap(s) is not None else '—'} | {state} |")
        STATUS.parent.mkdir(parents=True, exist_ok=True)
        STATUS.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(self) -> None:
        self.write_status()
        while True:
            self.reap()
            waiting = [s for s in self.slugs if s not in self.done and s not in self.procs
                       and self.cooldown.get(s, 0) <= time.time()]
            cooling = [s for s in self.slugs if s not in self.done and s not in self.procs and s not in waiting]
            tail = [r.get("status") for r in platform_rows(self.contest)[self.start_rows:]][-3:]
            if len(tail) == 3 and all(x == "HARNESS_ERROR" for x in tail):
                say("连续 3 次提交都是 HARNESS_ERROR：网页自动化可能失效（页面改版或登录过期）。"
                    "已停止，避免白白消耗名额。看 archive/platform_results.jsonl 最后几行的 error。")
                notify("九坤练习赛", "网页自动化连续出错，已停止")
                self.stop()
                break
            avail = self.available()
            if avail <= 0 and not self.procs:
                say("提交名额用完。")
                break
            phase1 = self.phase1()
            if phase1:  # 第一阶段只跑没满分的题
                waiting = [s for s in waiting if not self.reached(s)]
            elif self.phase_announced != 2:
                self.phase_announced = 2
                say("✓ 所有题都已满分（1500），进入第二阶段：继续往更快搜，提高排名。")
            # 名额用完的题不再启动（cap 随阶段变化，所以每次重新算，不永久标记）
            waiting = [s for s in waiting if self.cap(s) is None or used(self.contest, s) < self.cap(s)]
            if phase1 and not waiting and not self.procs and not cooling and \
                    all(self.reached(s) or (self.cap(s) is not None and used(self.contest, s) >= self.cap(s))
                        for s in self.slugs if s not in self.done):
                # 没满分的题名额都用完了：直接进入第二阶段，把剩下名额给已满分的题继续提速
                for s in self.slugs:
                    if s not in self.done and not self.reached(s):
                        self.done[s] = "名额用完，未达满分"
                continue
            if not waiting and not self.procs and not cooling:
                say("所有题目的名额都已用完。")
                break
            # 已用名额少的题先跑
            waiting.sort(key=lambda s: used(self.contest, s))
            while waiting and len(self.procs) < self.parallel and avail > 0:
                slug = waiting.pop(0)
                share = max(1, avail // (len(waiting) + 1))
                if (c := self.cap(slug)) is not None:
                    share = min(share, c - used(self.contest, slug))
                if share > 0:
                    self.launch(slug, min(share, avail))
                avail = self.available()
            time.sleep(10)
        self.write_status()

    def stop(self) -> None:
        for proc, _, _ in self.procs.values():
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m autosubmit auto")
    ap.add_argument("url", help="比赛网址或其中任意一道题的网址")
    ap.add_argument("--budget", type=int, default=100, help="整场共用的提交次数上限（含已用的）")
    ap.add_argument("--agent", default="auto", help="codex / claude / codex,claude（轮流）；auto=装了哪个用哪个，优先 codex")
    ap.add_argument("--lang", choices=["cuda", "cute"], default="cuda")
    ap.add_argument("--per-problem", type=int, default=None, help="每道题最多提交几次（如 10）；不设则按 --budget 平均分")
    ap.add_argument("--parallel", type=int, default=3, help="同时搜索几道题（平台评测本身仍串行）")
    ap.add_argument("--rounds", type=int, default=500)
    ap.add_argument("--only", nargs="*", help="只做这些题（slug）")
    a = ap.parse_args(argv)

    contest, hint = parse_url(a.url)
    agents = pick_agents(a.agent).split(",")
    LOGS.mkdir(exist_ok=True)
    if not contest.startswith("practice-"):
        a.parallel = 1  # 正式赛每次提交要人工确认，只能一个一个来
        say("这不是练习赛：每次提交都会在本窗口问你 y/N。")
    say(f"比赛 {contest} · agent {','.join(agents)} · 总名额 {a.budget}（已用 {used(contest)}）")

    slugs = discover_and_fetch(contest, hint, a.lang, a.only)
    slugs = seed_all(contest, slugs, agents, a.lang)
    if not slugs:
        return 1
    runner = Runner(contest, slugs, a.budget, agents, a.rounds, a.parallel, a.lang, a.per_problem)

    def hang_up(signum, frame):   # 关掉终端窗口（SIGHUP）或 kill（SIGTERM）也走正常收尾，停掉各题驱动
        raise KeyboardInterrupt

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, hang_up)
    try:
        runner.run()
    except KeyboardInterrupt:
        say("收到中断，停止所有搜索（成绩都已保存，下次双击继续）。")
        runner.stop()
    say(f"状态表：{STATUS.relative_to(REPO)}")
    print(STATUS.read_text(encoding="utf-8"))
    notify("九坤练习赛", "自动搜索结束，看 archive/auto_status.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
