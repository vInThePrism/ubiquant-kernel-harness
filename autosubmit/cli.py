"""稳定的提交层 CLI：python -m autosubmit {auto|login|fetch|submit|run|read|import-best} ...

输出一行 JSON 到 stdout，并把记录追加到 archive/platform_results.jsonl。接口见 autosubmit/CONTRACT.md。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from .platform import (DEFAULT_LOG, DEFAULT_PROFILE, DEFAULT_HEADLESS, BASE_URL, REPO_ROOT, PlatformError,
                       PlatformExecutor, append_log, eval_lock)
from . import budget, hooks


def needs_confirm(contest: str, confirm_flag: bool) -> bool:
    """非练习赛默认要求人工确认（正式赛自动化尚未获主办方许可）。"""
    return not contest.startswith("practice-")


def fetch_to_repo(contest: str, problem: str, lang: str, profile: Path, headless: bool,
                  repo: Path = REPO_ROOT, ex: PlatformExecutor | None = None) -> dict:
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


def import_best(ex, contest: str, problem: str, lang: str, repo: Path = REPO_ROOT, tries: int = 5) -> dict:
    """把平台上本账号最快的 Accepted 提交写成 problems/<slug>/scratch/platform_best.* 与 official_baseline.json。"""
    rows = ex.list_submissions(contest, problem)
    accepted = [r for r in rows if r.get("status") == "ACCEPTED" and r.get("lang") in (lang, None)]
    if not accepted:
        return {"status": "NONE", "problem": problem, "listed": len(rows)}
    accepted.sort(key=lambda r: r.get("total_us") or float("inf"))
    reasons = []
    for row in accepted[:tries]:
        detail = ex.read_submission_source(row["submission_id"])
        code = detail.pop("source", "")
        if detail.get("status") != "ACCEPTED" or not code.strip():
            reasons.append(f"{row['submission_id']}: {detail.get('status')} / 源码 {len(code)} 字符")
            continue
        if detail.get("tests_total") and detail.get("tests_passed") != detail["tests_total"]:
            reasons.append(f"{row['submission_id']}: 用例未全过")
            continue
        folder = repo / "problems" / problem
        (folder / "scratch").mkdir(parents=True, exist_ok=True)
        source = folder / "scratch" / ("platform_best" + (".cu" if lang == "cuda" else ".py"))
        source.write_text(code, encoding="utf-8")
        record = {"contest": contest, "problem": problem, "lang": lang, "status": "ACCEPTED",
                  "source_sha": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "file": str(source.relative_to(repo)), "imported_at": time.time(),
                  **{k: detail.get(k) for k in ("total_us", "points", "tests_passed", "tests_total",
                                                "submission_id", "url", "cases") if detail.get(k) is not None}}
        (folder / "official_baseline.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        return {"status": "IMPORTED", **{k: record.get(k) for k in ("problem", "total_us", "submission_id", "file")}}
    return {"status": "NO_SOURCE", "problem": problem, "reasons": reasons}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["auto"]:
        from .orchestrator import main as auto_main
        return auto_main(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m autosubmit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("auto", help="一键全自动（参数见 python -m autosubmit auto -h）")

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
        if name == "submit":
            p.add_argument("--repeat", type=int, default=0, metavar="N",
                           help="同源码复测：该源码已 ACCEPTED 且确定结果少于 N 次时再交一次（默认 0 = 永不重复提交）")
    p_read = sub.add_parser("read", help="读取某个提交详情")
    p_read.add_argument("submission_id")
    p_read.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    p_read.add_argument("--headless", action="store_true", default=DEFAULT_HEADLESS)

    p_imp = sub.add_parser("import-best", help="从 My submissions 取本账号这道题最快的 Accepted 提交及其源码（不提交）")
    p_imp.add_argument("--contest", required=True)
    p_imp.add_argument("--problem", required=True)
    p_imp.add_argument("--lang", choices=["cuda", "cute"], required=True)
    p_imp.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    p_imp.add_argument("--headless", action="store_true", default=DEFAULT_HEADLESS)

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

    if args.cmd == "import-best":
        try:
            # 只读操作，不占评测锁；单独一把锁避免并行种子同时拉起后台浏览器。
            with eval_lock(Path.home() / ".iquest-read.lock", timeout_s=240), \
                    PlatformExecutor(args.profile, headless=args.headless) as ex:
                res = import_best(ex, args.contest, args.problem, args.lang)
        except PlatformError as e:
            res = {"status": "HARNESS_ERROR", "error": str(e)}
        except Exception as e:
            res = {"status": "HARNESS_ERROR", "error": f"{type(e).__name__}: {e}"}
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("status") == "IMPORTED" else 1

    if args.cmd == "read":
        with PlatformExecutor(args.profile, headless=args.headless) as ex:
            print(json.dumps(ex.read_submission(args.submission_id), ensure_ascii=False))
        return 0

    code = args.file.read_text(encoding="utf-8")
    lint_cmd = hooks.command("lint", lang=args.lang, file=str(args.file))
    if lint_cmd:  # 静态检查属于实现层，经 hooks.toml 调用；退出码非 0 即拒绝
        p = subprocess.run(lint_cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        if p.returncode:
            print(json.dumps({"status": "LINT_ERROR", "violations": p.stdout.strip()[-2000:] or p.stderr.strip()[-2000:]},
                             ensure_ascii=False))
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
    with eval_lock():  # 名额检查、提交、记账在同一把锁里，多个进程并发也不会超用
        prior = budget.prior_result(args.contest, args.problem, record["code_sha256"], args.log) \
            if args.cmd == "submit" else None
        repeat_why = (budget.repeat_refusal(args.contest, args.problem, record["code_sha256"], args.repeat, args.log)
                      if prior and args.repeat > 0 else "no repeat requested")
        if prior and repeat_why:
            # 同一份源码已经正式评测过：直接返回旧结果，不再花名额（2026-11-25 同一错误种子被交了 7 次）
            print(json.dumps({**prior, "cached": True,
                              **({"repeat_refused": repeat_why} if args.repeat > 0 else {})}, ensure_ascii=False))
            return 0 if prior.get("status") == "ACCEPTED" else 1
        if prior:
            record["repeat_of"] = prior.get("submission_id")
        why = budget.refusal(args.contest, args.problem, args.log) if args.cmd == "submit" else None
        if why:
            print(json.dumps({"status": "BUDGET_EXHAUSTED", "reason": why}, ensure_ascii=False))
            return 1
        try:
            with PlatformExecutor(args.profile, headless=args.headless) as ex:
                fn = ex.run if args.cmd == "run" else ex.submit
                res = fn(args.contest, args.problem, args.lang, code, timeout_s=args.timeout)
        except PlatformError as e:
            res = {"status": "HARNESS_ERROR", "error": str(e)}
        except Exception as e:  # 浏览器崩溃等也要记账：按钮可能已经点下
            res = {"status": "HARNESS_ERROR", "error": f"{type(e).__name__}: {e}"}
        record.update(res)
        append_log(record, args.log)
    print(json.dumps(record, ensure_ascii=False))
    return 0 if res.get("status") in ("ACCEPTED", "PASSED") else 1


if __name__ == "__main__":
    sys.exit(main())
