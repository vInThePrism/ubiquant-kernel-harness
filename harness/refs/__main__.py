"""python -m harness.refs {prepare|fetch|list|catalog} --problem SLUG [--agent claude]

prepare = scout（agent 选参考，可联网）→ fetch（git 稀疏检出）→ 兜底（关键词匹配 catalog）→ 写 oracle。
任何情况下结束时都保证至少有一个可用的 seed 参考，否则退出码 1。
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tomllib

from . import REPO, CATALOG, catalog, fetch, files, has_seed, keyword_pick, load, refs_path, save, spec_ref

SCOUT_PROMPT = """你是 GPU kernel 参考实现的侦察员。目标：为题目 `{slug}` 找到**最强、可合法复用**的开源参考实现，让后续 agent 在它的基础上移植和优化，而不是从零写。

读：`problems/{slug}/spec/problem.md`（平台题面）、`problems/{slug}/spec/{starter}`（起始代码/签名）、`harness/refs/catalog.toml`（已核实的强参考库目录）。

要求：
1. 先判断算子本质（例如矩阵幂 = 反复平方的 FP32 GEMM；SwiGLU 反向 = 逐元素带宽受限），以及精度要求（FP32 / BF16 / FP8）、目标卡（H20 = Hopper sm_90）。
2. 从 catalog 里挑最贴近的；catalog 不够时用网络搜索 GitHub 上的开源实现（优先：同一算子、Hopper/sm_90 或通用 CUDA、纯 CUDA C++ 自包含、MIT/BSD/Apache 许可、有性能数据）。只写你确认存在的仓库与文件路径（相对仓库根，默认分支）。
3. 平台只接受自包含 CUDA C++（不能 include CUTLASS/CuTe/Thrust）或 CuTe DSL。依赖 CUTLASS 头文件的实现只能做 `oracle`（架构参考），不能做 `seed`。
4. 写 `problems/{slug}/refs.toml`，1–4 项，**至少一项 role = "seed"**（最适合直接移植成种子解的那个）：
```
[[ref]]
repo = "owner/name"
role = "seed"            # seed | oracle | related
paths = ["相对仓库根的文件路径", "..."]   # 只列真正需要的文件，3–6 个以内
why = "一句话：为什么它强、和本题差在哪、移植要改什么"
```
只写这个文件，然后退出。"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness.refs")
    ap.add_argument("cmd", choices=["prepare", "fetch", "list", "catalog", "more"])
    ap.add_argument("--problem")
    ap.add_argument("--agent", default="claude", help="scout 用的 agent（会选 <agent>-scout 条目，可联网）")
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--no-scout", action="store_true", help="只用 catalog 关键词兜底")
    ap.add_argument("--force", action="store_true", help="已有参考也重新 scout")
    a = ap.parse_args(argv)
    if a.cmd == "catalog":
        print(json.dumps({k: {"repo": v["repo"], "role": v["role"]} for k, v in catalog().items()}, ensure_ascii=False))
        return 0
    if not a.problem:
        ap.error("--problem required")
    slug = a.problem
    if a.cmd == "list":
        print(json.dumps({"refs": load(slug), "files": files(slug)}, ensure_ascii=False))
        return 0
    if a.cmd == "fetch":
        refs = fetch(slug)
        print(json.dumps([{k: r.get(k) for k in ("repo", "role", "status", "license", "commit")} for r in refs], ensure_ascii=False))
        return 0 if has_seed(refs) else 1

    if a.cmd == "more":
        # C：已有参考都移植过之后，补找一次新参考（每题只做一次；--force 可再来）
        state = REPO / "problems" / slug / "scratch" / "rescout.json"
        if state.is_file() and not a.force:
            print(json.dumps({"problem": slug, "more": "skipped (already done)"}, ensure_ascii=False))
            return 0
        old = load(slug)
        msg = scout(slug, a.agent, a.timeout, exclude=[r["repo"] for r in old])
        new = [r for r in load(slug) if r["repo"] not in {x["repo"] for x in old}] if refs_path(slug).is_file() else []
        save(slug, [{k: v for k, v in r.items() if k != "files"} for r in old] + new)
        refs = fetch(slug)
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"added": [r["repo"] for r in new], "log": msg}, ensure_ascii=False))
        _set_oracle(slug, files(slug, ("seed", "oracle")))
        print(json.dumps({"problem": slug, "added": [r["repo"] for r in new], "log": msg,
                          "status": {r["repo"]: r.get("status") for r in refs}}, ensure_ascii=False))
        return 0

    # prepare
    log = []
    if has_seed(load(slug)) and files(slug, ("seed",)) and not a.force:
        log.append("已有可用参考，跳过 scout")
    else:
        if not a.no_scout:
            msg = scout(slug, a.agent, a.timeout)
            log.append(msg)
            if not refs_path(slug).is_file() or not any(r.get("role") == "seed" for r in load(slug)):
                for other in ("claude", "codex"):  # 一个 agent 登录失效或没给出 seed，换另一个
                    if other != a.agent:
                        log.append(scout(slug, other, a.timeout))
                        break
        refs = load(slug)
        if not any(r["repo"] == "tensara/problems" for r in refs):
            refs.insert(0, spec_ref(slug))
            save(slug, refs)
        refs = fetch(slug)
        if not has_seed(refs):  # scout 没给出能用的 seed：关键词兜底，保证一定有强 base
            text = _spec_text(slug)
            extra = [r for r in keyword_pick(slug, text) if r["repo"] not in {x["repo"] for x in refs}
                     or r["paths"] != next((x["paths"] for x in refs if x["repo"] == r["repo"]), None)]
            save(slug, [{k: v for k, v in r.items() if k != "files"} for r in refs] + extra)
            refs = fetch(slug)
            log.append("scout 未给出可用 seed，按关键词兜底")
    refs = load(slug)
    oracle = files(slug, ("seed", "oracle"))
    _set_oracle(slug, oracle)
    out = {"problem": slug, "log": log, "seed_files": files(slug, ("seed",)), "oracle_files": oracle,
           "refs": [{k: r.get(k) for k in ("repo", "role", "status", "license")} for r in refs]}
    print(json.dumps(out, ensure_ascii=False))
    # 没有 seed 也继续：种子 agent 按 spec + related 参考实现（不硬塞不相关的 seed）
    return 0 if (out["seed_files"] or files(slug, ("related", "spec"))) else 1


def _spec_text(slug: str) -> str:
    d = REPO / "problems" / slug / "spec"
    return " ".join(p.read_text(errors="ignore")[:20000] for p in d.glob("*") if p.suffix in (".md", ".cu", ".py"))


MORE_PROMPT = """

**补充侦察**：下面这些仓库已经在用、都已移植过，不要再写它们：
{existing}
请找 1–3 个**新的**、同一算子的高性能实现（不同的写法更好），例如 NVIDIA/apex、NVIDIA/TensorRT-LLM、
Oneflow-Inc/oneflow、linkedin/Liger-Kernel（Triton 写的只能做 oracle/related 结构参考）、pytorch/pytorch 里别的路径等。
refs.toml 里只写这些新仓库。"""


def scout(slug: str, agent: str, timeout: int, exclude=()) -> str:
    from harness.loop.workspace import session
    table = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())
    name = f"{agent}-scout" if f"{agent}-scout" in table else agent
    if not shutil.which(table[name]["cmd"][0]):
        return f"scout 跳过：没有 {table[name]['cmd'][0]}"
    spec = REPO / "problems" / slug / "spec"
    starter = next((p.name for p in spec.glob("starter.*")), "starter.cu")
    prompt = SCOUT_PROMPT.format(slug=slug, starter=starter)
    if exclude:
        prompt += MORE_PROMPT.format(existing="\n".join(f"- {r}" for r in exclude))
    inputs = [str(p.relative_to(REPO)) for p in spec.glob("*") if p.is_file() and p.name != "page.html"]
    inputs += [str(CATALOG.relative_to(REPO)), "AGENTS.md"]
    out = f"problems/{slug}/refs.toml"
    logf = REPO / "logs" / f"refs-scout-{slug}.log"
    rc = session(REPO, inputs, {out}, [c.replace("{prompt}", prompt) for c in table[name]["cmd"]], timeout, logf)
    if rc or not refs_path(slug).is_file():
        return f"scout 失败 rc={rc}（{logf.relative_to(REPO)}）"
    try:
        refs = [r for r in load(slug) if re.fullmatch(r"[\w.-]+/[\w.-]+", str(r.get("repo", ""))) and r.get("paths")]
    except tomllib.TOMLDecodeError as e:
        refs_path(slug).unlink()
        return f"scout 写的 refs.toml 解析失败：{e}"
    for r in refs:
        r["role"] = r.get("role") if r.get("role") in ("seed", "oracle", "related") else "related"
    save(slug, refs)
    return f"scout 选了 {len(refs)} 个参考"


def _set_oracle(slug: str, paths: list[str]) -> None:
    """problem.toml 的 oracle = 参考文件，供 ForgeKernel teacher 蒸馏里程碑。"""
    toml = REPO / "problems" / slug / "problem.toml"
    if not toml.is_file() or not paths:
        return
    text = re.sub(r"(?m)^oracle\s*=.*\n?", "", toml.read_text())
    toml.write_text(text.rstrip("\n") + "\noracle = " + json.dumps(paths[:6], ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())
