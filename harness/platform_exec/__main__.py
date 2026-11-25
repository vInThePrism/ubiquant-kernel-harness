"""CLI：python -m harness.platform_exec {login|run|submit|read|fetch} ...

输出一行 JSON 到 stdout，并把记录追加到 archive/platform_results.jsonl。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from .executor import (DEFAULT_LOG, DEFAULT_PROFILE, DEFAULT_HEADLESS, BASE_URL, PlatformError,
                       PlatformExecutor, append_log, eval_lock)


def needs_confirm(contest: str, confirm_flag: bool) -> bool:
    """非练习赛默认要求人工确认（正式赛自动化尚未获主办方许可）。"""
    return not contest.startswith("practice-")


def fetch_to_repo(contest: str, problem: str, lang: str, profile: Path, headless: bool,
                  repo: Path = Path(__file__).resolve().parents[2], ex: PlatformExecutor | None = None) -> dict:
    """抓题面写入 problems/<slug>/spec/（gitignore），并在缺失时生成 problem.toml 与目录骨架。
    传入已打开的 ex 时复用同一个浏览器（一键模式一次登录抓全部题）。"""
    from .parsers import parse_base_score
    if ex is None:
        with PlatformExecutor(profile, headless=headless) as own:
            page = own.fetch_problem(contest, problem, lang)
    else:
        page = ex.fetch_problem(contest, problem, lang)
    d = repo / "problems" / problem
    for sub in ("spec", "solution", "scratch"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    ext = ".cu" if lang == "cuda" else ".py"
    (d / "spec" / "problem.md").write_text(page["statement"], encoding="utf-8")
    (d / "spec" / ("starter" + ext)).write_text(page["starter"], encoding="utf-8")
    (d / "spec" / "page.html").write_text(page["html"], encoding="utf-8")
    (d / "wins_traps.md").touch()
    toml = d / "problem.toml"
    base = parse_base_score(page["statement"])
    created = not toml.exists()
    if created:
        toml.write_text(f'contest = "{contest}"\nlang = "{lang}"\n'
                        f'solution = "problems/{problem}/solution/solution{ext}"\n'
                        f'base = {base or 1000.0}\n', encoding="utf-8")
    return {"status": "FETCHED", "contest": contest, "problem": problem, "dir": str(d.relative_to(repo)),
            "statement_chars": len(page["statement"]), "starter_lines": page["starter"].count("\n") + 1,
            "problem_toml": "created" if created else "kept", "base_found": base}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness.platform_exec")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_login = sub.add_parser("login", help="打开浏览器，手动用 GitHub 登录一次")
    p_login.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    p_login.add_argument("--contest", default="", help="登录后打开的比赛（可省略）")

    for name in ("run", "submit"):
        p = sub.add_parser(name)
        p.add_argument("--contest", required=True)
        p.add_argument("--problem", required=True, help="题目 slug，如 gemm-relu")
        p.add_argument("--lang", choices=["cuda", "cute"], required=True)
        p.add_argument("--file", type=Path, required=True)
        p.add_argument("--note", default="", help="写入日志的备注（如变体名）")
        p.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
        p.add_argument("--headless", action="store_true", default=DEFAULT_HEADLESS)
        p.add_argument("--timeout", type=float, default=900)
        p.add_argument("--log", type=Path, default=DEFAULT_LOG)
    p_read = sub.add_parser("read", help="读取某个提交详情")
    p_read.add_argument("submission_id")
    p_read.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    p_read.add_argument("--headless", action="store_true", default=DEFAULT_HEADLESS)

    p_fetch = sub.add_parser("fetch", help="抓取题面与起始代码到 problems/<slug>/spec/（不提交）")
    p_fetch.add_argument("url", nargs="?", help="题目网址，如 https://.../contests/<contest>/problems/<slug>")
    p_fetch.add_argument("--contest")
    p_fetch.add_argument("--problem")
    p_fetch.add_argument("--lang", choices=["cuda", "cute"], default="cuda")
    p_fetch.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    p_fetch.add_argument("--headless", action="store_true", default=DEFAULT_HEADLESS)

    args = ap.parse_args(argv)

    if args.cmd == "fetch":
        from .parsers import parse_problem_url
        contest, problem = parse_problem_url(args.url) if args.url else (args.contest, args.problem)
        if not (contest and problem):
            ap.error("fetch 需要题目网址，或同时给 --contest 与 --problem")
        print(json.dumps(fetch_to_repo(contest, problem, args.lang, args.profile, args.headless), ensure_ascii=False))
        return 0

    if args.cmd == "login":
        with PlatformExecutor(args.profile, headless=False) as ex:
            user = ex.wait_login(args.contest, say=lambda m: print(m, file=sys.stderr))
        print(json.dumps({"status": "LOGGED_IN", "user": user}))
        return 0

    if args.cmd == "read":
        with PlatformExecutor(args.profile, headless=args.headless) as ex:
            print(json.dumps(ex.read_submission(args.submission_id), ensure_ascii=False))
        return 0

    code = args.file.read_text(encoding="utf-8")
    from harness.lint.rules import lint
    validation = lint(code, args.lang)
    if not validation["ok"]:
        print(json.dumps({"status": "LINT_ERROR", "violations": validation["violations"]}))
        return 1
    if needs_confirm(args.contest, True):
        print(f"[确认] {args.cmd} {args.contest}/{args.problem} {args.file}？(y/N) ", end="", file=sys.stderr, flush=True)
        ans = sys.stdin.readline()
        if ans.strip().lower() != "y":
            print(json.dumps({"status": "CANCELLED"}))
            return 1

    record = {"ts": time.time(), "cmd": args.cmd, "contest": args.contest, "problem": args.problem,
              "lang": args.lang, "file": str(args.file), "note": args.note,
              "code_sha256": hashlib.sha256(code.encode()).hexdigest()[:16]}
    try:
        with eval_lock():
            with PlatformExecutor(args.profile, headless=args.headless) as ex:
                fn = ex.run if args.cmd == "run" else ex.submit
                res = fn(args.contest, args.problem, args.lang, code, timeout_s=args.timeout)
    except PlatformError as e:
        res = {"status": "HARNESS_ERROR", "error": str(e)}
    record.update(res)
    append_log(record, args.log)
    print(json.dumps(record, ensure_ascii=False))
    return 0 if res.get("status") in ("ACCEPTED", "PASSED") else 1


if __name__ == "__main__":
    sys.exit(main())
