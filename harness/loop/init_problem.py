"""新题接入：python -m harness.loop.init_problem URL [--agent codex]

1. 用已登录的平台浏览器抓题面、起始代码，写入 problems/<slug>/spec/（gitignore）并生成 problem.toml；
2. 若没有解文件，让 agent 根据题面写 notes.md 和一份正确优先的种子解；
3. lint 种子解，打印下一步命令。不向平台提交任何东西。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from harness.platform_exec.__main__ import fetch_to_repo
from harness.platform_exec.executor import DEFAULT_PROFILE
from harness.platform_exec.parsers import parse_problem_url

REPO = Path(__file__).resolve().parents[2]

SEED_PROMPT = """读 AGENTS.md、{d}/spec/problem.md（平台题目页的文本）和 {d}/spec/{starter}（平台给的起始代码），参考 problems/gemm-relu/solution/solution.cu 的结构。只做下面三件事，然后退出：
1) 写 {d}/notes.md：函数签名、数据类型与内存布局、算子的精确数学定义、所有测试 shape、基础分与标程耗时（若题面给出）、题面实现约束、待人类确认。用自己的话写，不复制题面原文。
2) 写 {solution}：正确优先的简单实现，签名与起始代码完全一致，不加 @schedule 段。
3) 若题面给出的基础分与 {d}/problem.toml 中的 base 不同，改正 base；若给出标程总耗时，加一行 t_std_ms（毫秒）。
最后运行 python -m harness.lint --lang {lang} {solution}，error 必须清零。"""

REFRESH_PROMPT = """{d} 下已有旧比赛留下的 notes.md 和 {solution}，但题面可能变了。读 AGENTS.md、{d}/spec/problem.md 和 {d}/spec/{starter}，只做下面几件事，然后退出：
1) 按新题面重写 {d}/notes.md（同 init 要求：签名、布局、数学定义、shape、基础分与标程耗时、约束、待人类确认），用自己的话写。
2) 若 {solution} 的签名或语义与新起始代码不一致，改成正确优先的实现；一致则保留。
3) 核对 {d}/problem.toml 的 base；若题面给出标程总耗时，加一行 t_std_ms（毫秒）。
最后运行 python -m harness.lint --lang {lang} {solution}，error 必须清零。"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness.loop.init_problem")
    ap.add_argument("url", help="题目网址 .../contests/<contest>/problems/<slug>")
    ap.add_argument("--agent", default="codex", help="harness/loop/agents.toml 中的条目")
    ap.add_argument("--lang", choices=["cuda", "cute"], default="cuda")
    ap.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--refetch-only", action="store_true", help="只刷新 spec/，不调用 agent")
    ap.add_argument("--skip-fetch", action="store_true", help="spec/ 已抓好（一键模式先串行抓题，再并行写种子）")
    args = ap.parse_args(argv)

    contest, slug = parse_problem_url(args.url)
    if args.skip_fetch:
        spec = REPO / "problems" / slug / "spec"
        starter_file = spec / ("starter" + (".cu" if args.lang == "cuda" else ".py"))
        fetched = {"statement_chars": len((spec / "problem.md").read_text()) if (spec / "problem.md").exists() else 0,
                   "starter_lines": starter_file.read_text().count("\n") + 1 if starter_file.exists() else 0}
    else:
        fetched = fetch_to_repo(contest, slug, args.lang, args.profile, args.headless, REPO)
        print(json.dumps(fetched, ensure_ascii=False))
    if fetched["statement_chars"] < 200 or fetched["starter_lines"] < 3:
        print("题面或起始代码几乎为空：确认已登录、比赛已开始，或打开 spec/page.html 检查页面。", file=sys.stderr)
        return 1

    d = f"problems/{slug}"
    toml_path = REPO / d / "problem.toml"
    cfg = tomllib.loads(toml_path.read_text())
    solution = cfg["solution"]
    refresh = cfg.get("contest") != contest
    if refresh:  # 同名题出现在新一场练习赛：换比赛名、清掉旧标程耗时，让 agent 按新题面核对
        text = re.sub(r'(?m)^contest\s*=.*$', f'contest = "{contest}"', toml_path.read_text())
        text = re.sub(r'(?m)^t_std_ms\s*=.*\n?', "", text)
        toml_path.write_text(text)
    if args.refetch_only or ((REPO / solution).exists() and not refresh):
        print(f"保留已有解文件 {solution}", file=sys.stderr)
    else:
        tpl = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())[args.agent]["cmd"]
        starter = "starter" + (".cu" if args.lang == "cuda" else ".py")
        tmpl = REFRESH_PROMPT if (REPO / solution).exists() else SEED_PROMPT
        prompt = tmpl.format(d=d, starter=starter, solution=solution, lang=args.lang)
        rc = subprocess.run([c.replace("{prompt}", prompt) for c in tpl], cwd=REPO).returncode
        if rc or not (REPO / solution).exists():
            print(f"agent 退出码 {rc}，或没有写出 {solution}", file=sys.stderr)
            return 1

    lint = subprocess.run([sys.executable, "-m", "harness.lint", "--lang", args.lang, solution],
                          cwd=REPO, capture_output=True, text=True)
    print(lint.stdout.strip())
    if lint.returncode:
        return 1
    print(f"\n先核对 {d}/notes.md 与 {d}/problem.toml，然后：\n"
          f"python -m harness.loop --problem {slug} --agent {args.agent} --rounds 1 --max-submissions 3",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
