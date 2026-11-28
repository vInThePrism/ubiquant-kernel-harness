"""新题接入：python -m harness.loop.init_problem URL [--agent codex]

1. 用已登录的平台浏览器抓题面、起始代码，写入 problems/<slug>/spec/（gitignore）并生成 problem.toml；
2. 若没有解文件，让 agent 根据题面写 notes.md 和一份正确优先的种子解；
3. lint 种子解，打印下一步命令。不向平台提交任何东西。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib

from harness.loop.workspace import run_limited
from pathlib import Path

from autosubmit.cli import fetch_to_repo
from autosubmit.platform import DEFAULT_PROFILE
from autosubmit.parsers import parse_problem_url

REPO = Path(__file__).resolve().parents[2]

SEED_PROMPT = """读 AGENTS.md、{d}/spec/problem_latex.md（平台题目页文本，公式是 LaTeX；没有这个文件才读 spec/problem.md）、{d}/spec/{starter}（平台给的起始代码）和 {d}/refs.toml（已检出的开源强参考，文件在 vendor/refs/ 下）。**不要从零写**：以 role = "seed" 的参考为基础移植；如果 seed 和本题算法明显不是一回事（例如给图算法题配了 GEMM），忽略它，改用 oracle/related 参考的算法结构，参考都不适用时按题面实现成熟的标准 GPU 算法。
**语义以 tensara 的 def.py 为准**（vendor/refs/tensara__problems/problems/<题>/def.py：reference_solution 是平台的参考实现，generate_test_cases 是真实测试数据与参数，verify_result 是容差）。题面公式本身可能有笔误或前后矛盾（2026-11-25 max-pool-3d：题面主公式最后一个轴漏写了 dilation，而输出尺寸公式和评测用的 PyTorch 都对三个轴做 dilation；照主公式写导致整题错答）。语义冲突时以评测实际运行的参考实现为准；没有 def.py 时选与题面其余部分（输出尺寸、测试参数、注释）一致的解释，并写进「待人类确认」。签名以 starter 为准。**不要因为歧义而退出**：冲突写进 notes.md 的「待人类确认」，然后继续把解写完。
{refs}
只做下面几件事，然后退出：
0) 写 {d}/insights.md（第一性原理分析，后续每轮都按它选方向）：
   - 每个测试用例：必须搬运的字节数（考虑步长/dilation 只读到的部分）、FLOPs、在 H20 上的下限（HBM ≈4.0 TB/s 实际可达约 3.5；FP32 CUDA core ≈44 TFLOPS；TF32 tensor ≈74；FP16/BF16 tensor ≈148，FP32 累加），判断访存受限还是计算受限；把下限加总和 T_std 对比。
   - 精度：读 verify_result 的容差和 generate_test_cases 的输入分布，判断能否用更低精度（TF32/FP16/BF16 tensor core）计算而不越过容差，给出估算依据。
   - 算法：有没有渐进复杂度更低或搬运更少的做法（例如稀疏数据先压缩、可分离的归约、跳过永远读不到的数据、多次运算合并）。
   - 「下一步假设」：H1…H5，按预期总耗时收益从大到小排序，每条写清改什么、预期收益多少、风险（正确性/精度）。只列结构性大改动，不列 unroll/swizzle 这类微调。
1) 写 {d}/notes.md：函数签名、数据类型与内存布局、算子的精确数学定义、所有测试 shape、基础分与标程耗时（若题面给出）、题面实现约束、待人类确认；再写「参考来源」一节：用了哪个仓库哪个文件（commit、许可证）、它和本题的差异、移植时改了什么。用自己的话写，不复制题面原文。spec 参考（tensara/problems 的 def.py）给出平台同源的签名、测试 shape 和参考实现，用来核对语义。
2) 写 {solution}：把 seed 参考移植成自包含的 CUDA C++（只用 CUDA/标准库头文件，不能 include CUTLASS/CuTe/Thrust），保留它的核心结构（tile、warptiling、向量化访存、双缓冲等），签名与起始代码完全一致，不加 @schedule 段；先保证正确（边界、非整除尺寸、题面所有参数取值）。复制了参考代码就在文件头注释里保留原版权与许可声明。
3) 若题面给出的基础分与 {d}/problem.toml 中的 base 不同，改正 base；若给出标程总耗时，加一行 t_std_ms（毫秒）。
最后运行 python -m harness.lint --lang {lang} {solution}，error 必须清零。"""

REFRESH_PROMPT = """{d} 下已有旧比赛留下的 notes.md 和 {solution}，但题面可能变了。读 AGENTS.md、{d}/spec/problem.md 和 {d}/spec/{starter}，只做下面几件事，然后退出：
1) 按新题面重写 {d}/notes.md（同 init 要求：签名、布局、数学定义、shape、基础分与标程耗时、约束、待人类确认），用自己的话写。
2) 若 {solution} 的签名或语义与新起始代码不一致，以 {d}/refs.toml 中 role = "seed" 的开源参考为基础重新移植（不要从零写，复制须保留许可声明）；一致则保留。
3) 核对 {d}/problem.toml 的 base；若题面给出标程总耗时，加一行 t_std_ms（毫秒）。
最后运行 python -m harness.lint --lang {lang} {solution}，error 必须清零。"""


def refs_summary(slug: str) -> str:
    from harness import refs
    rows = [r for r in refs.load(slug) if str(r.get("status", "")).startswith("ok")]
    return "\n".join(f"- [{r['role']}] {r['repo']}（{r.get('license')}）：{r.get('why', '')[:200]}；文件："
                     + ", ".join(f for f in refs.files(slug) if refs.local_dir(r['repo']).name in f)[:600] for r in rows)


def _last_json(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return {}


def restore_official_seed(contest, slug, lang):
    from .champion import official_champion
    from .driver import ProblemCfg

    folder = REPO / "problems" / slug
    cfg = ProblemCfg.load(slug)
    suffix = ".cu" if lang == "cuda" else ".py"
    solution = (REPO / cfg.solution).with_suffix(suffix)
    cfg.contest, cfg.lang = contest, lang
    if os.getenv("HARNESS_IMPORT_BEST", "1") != "0":
        # 平台上本账号最快的 Accepted 提交就是起点：读它的源码，不重新生成种子。
        try:
            got = subprocess.run([sys.executable, "-m", "autosubmit", "import-best", "--contest", contest,
                                  "--problem", slug, "--lang", lang], cwd=REPO, capture_output=True, text=True,
                                 timeout=300)
            print(f"{slug}: import-best {(got.stdout.strip() or got.stderr.strip())[-300:]}", file=sys.stderr)
        except subprocess.TimeoutExpired:
            print(f"{slug}: import-best 超时，改用本地归档", file=sys.stderr)
    champion = official_champion(REPO, cfg, solution)
    if champion:
        record, source = champion
        lint = subprocess.run([sys.executable, "-m", "harness.lint", "--lang", lang, str(source)],
                              cwd=REPO, capture_output=True, text=True)
        if lint.returncode:
            print(f"{slug}: 已归档官方冠军未通过 lint：{lint.stdout}", file=sys.stderr)
            return 1
        if not (folder / "local.py").is_file():
            print(f"{slug}: 找到官方冠军 {record['total_us']} μs，缺少 local.py，本题只走平台 B 轨。", file=sys.stderr)
        if cfg.solution != str(solution.relative_to(REPO)):
            print(f"{slug}: 请先将 problem.toml 的解文件设为 {solution.name}。", file=sys.stderr)
            return 1
        if solution != source:
            solution.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, solution)
        if (problem := folder / "problem.toml").is_file():
            text = problem.read_text()
            refreshed = re.sub(r'(?m)^contest\s*=.*$', f'contest = "{contest}"', text)
            if refreshed != text:
                problem.write_text(re.sub(r'(?m)^t_std_ms\s*=.*\n?', "", refreshed))
        print(f"{slug}: 复用官方冠军 {record['total_us']} μs，从该源码开始搜索。")
        return 0
    if not (folder / "local.py").is_file():
        # 平台上一次 Accepted 都没有：只能生成种子（平台 Run 验证），搜索阶段只走平台 B 轨。
        print(f"{slug}: 平台上还没有 Accepted 提交，也没有 local.py：生成种子，本题只走平台 B 轨。", file=sys.stderr)
        return "platform-run"
    print(f"{slug}: 平台上还没有 Accepted 提交：生成种子。", file=sys.stderr)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness.loop.init_problem")
    ap.add_argument("url", help="题目网址 .../contests/<contest>/problems/<slug>")
    ap.add_argument("--agent", default="codex", help="harness/loop/agents.toml 中的条目")
    ap.add_argument("--lang", choices=["cuda", "cute"], default="cuda")
    ap.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--require-local-adapter", action="store_true", help="skip problems without a local.py evaluator")
    ap.add_argument("--refetch-only", action="store_true", help="只刷新 spec/，不调用 agent")
    ap.add_argument("--run-retries", type=int, default=3,
                    help="种子用平台 Run 验证（不占提交名额），失败交回 agent 修的次数；-1 = 不用 Run")
    ap.add_argument("--no-refs", dest="refs", action="store_false", help="不准备开源参考（不推荐）")
    ap.add_argument("--scout-agent", help="找参考的 agent（默认装了 claude 就用 claude，可联网搜索）")
    ap.add_argument("--skip-fetch", action="store_true", help="spec/ 已抓好（一键模式先串行抓题，再并行写种子）")
    args = ap.parse_args(argv)

    contest, slug = parse_problem_url(args.url)
    if args.require_local_adapter:
        try:
            restored = restore_official_seed(contest, slug, args.lang)
        except (OSError, ValueError, KeyError) as exc:
            print(f"{slug}: 无法恢复官方冠军：{exc}", file=sys.stderr)
            return 1
        if restored == "platform-run":
            if args.run_retries < 0:
                args.run_retries = 3   # 没有 A 轨可验证种子，改用平台 Run（不占提交名额）
        elif restored is not None:
            return restored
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
    starter = "starter" + (".cu" if args.lang == "cuda" else ".py")
    from harness.spec_text import write_for
    write_for(REPO / "problems" / slug / "spec")  # 公式还原成 LaTeX：spec/problem_latex.md
    if not args.refetch_only and args.refs:
        # 先准备开源强参考：scout（可联网）→ git 检出 → 关键词兜底；保证有一个强 base 可移植
        scout = args.scout_agent or args.agent
        r = subprocess.run([sys.executable, "-m", "harness.refs", "prepare", "--problem", slug, "--agent", scout],
                           cwd=REPO, capture_output=True, text=True)
        print(r.stdout.strip()[-1500:], flush=True)
        if r.returncode:
            print(f"没能准备参考 kernel：{r.stderr[-800:]}", file=sys.stderr)
            return 1
    if args.refetch_only or ((REPO / solution).exists() and not refresh):
        print(f"保留已有解文件 {solution}", file=sys.stderr)
    else:
        tpl = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())[args.agent]["cmd"]
        tmpl = REFRESH_PROMPT if (REPO / solution).exists() else SEED_PROMPT
        prompt = tmpl.format(d=d, starter=starter, solution=solution, lang=args.lang, refs=refs_summary(slug))
        rc = run_limited([c.replace("{prompt}", prompt) for c in tpl], REPO, REPO / "logs" / f"seed-{slug}-{args.agent}.log",
                         timeout=3600)
        if rc or not (REPO / solution).exists():
            print(f"agent 退出码 {rc}，或没有写出 {solution}", file=sys.stderr)
            return 1

    tpl = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())[args.agent]["cmd"]
    retries = max(0, args.run_retries)
    for attempt in range(retries + 1):
        lint = subprocess.run([sys.executable, "-m", "harness.lint", "--lang", args.lang, solution],
                              cwd=REPO, capture_output=True, text=True)
        print(lint.stdout.strip())
        why = f"lint 未通过：{lint.stdout.strip()[-2000:]}" if lint.returncode else None
        if not why and args.run_retries >= 0:
            # 平台 Run 只跑 sample、不占提交名额：种子先在真 H20 上编译并验对
            run = subprocess.run([sys.executable, "-m", "autosubmit", "run", "--contest", contest, "--problem", slug,
                                  "--lang", args.lang, "--file", solution], cwd=REPO, capture_output=True, text=True)
            res = _last_json(run.stdout)
            status = str(res.get("status")).upper()
            print(json.dumps({"seed_run": status, "attempt": attempt}), flush=True)
            if status in ("PASSED", "ACCEPTED"):
                break
            if status in ("HARNESS_ERROR", "NONE", "CANCELLED"):
                print(f"平台 Run 不可用：{res.get('error') or run.stderr[-500:]}", file=sys.stderr)
                return 1
            sections = res.get("sections") or {}
            why = f"平台 Run 状态 {status}\n" + "\n".join(
                f"[{k}]\n{v[-1500:]}" for k, v in sections.items() if v and k != "Input")
        elif not why:
            break
        if attempt == retries:
            print(why, file=sys.stderr)
            return 1
        fix = (f"读 AGENTS.md 和 {d}/notes.md。{solution} 没通过检查：\n```\n{why[-3500:]}\n```\n"
               f"只修这个问题，保持正确优先；签名与 {d}/spec/{starter} 一致。改完运行 "
               f"python -m harness.lint --lang {args.lang} {solution}，然后退出。")
        run_limited([c.replace("{prompt}", fix) for c in tpl], REPO, REPO / "logs" / f"seed-{slug}-{args.agent}-fix{attempt}.log",
                    timeout=3600)
    try:  # ForgeKernel 风格的题目合同：题面/起始代码/problem.toml 推导出 v1，未核实字段列给人看
        from harness.contract import missing_for_submission, sync, unresolved
        profile = sync(slug, REPO)
        print(json.dumps({"contract_version": profile["contract_version"], "unresolved": len(unresolved(profile)),
                          "missing_for_submission": missing_for_submission(profile)}, ensure_ascii=False),
              file=sys.stderr)
    except Exception as exc:
        print(f"题目合同未生成：{exc}", file=sys.stderr)
    print(f"\n先核对 {d}/notes.md 与 {d}/problem.toml，然后：\n"
          f"python -m harness.loop --problem {slug} --agent {args.agent} --rounds 1 --max-submissions 3",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
