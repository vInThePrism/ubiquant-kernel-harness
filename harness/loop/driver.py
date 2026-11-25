"""模型无关的自进化优化循环（驱动在 agent 外运行）。

token 只花在两类 agent 会话上：
  编码轮：按 insights.md 选一条假设 → 改解文件 → 写 round_report.md
  反思轮：读历史摘要 + ncu 摘要 + 代码 → 重写 insights.md（证据 → 机制 → 排序假设）
其余全部是脚本（零 token）：守卫、lint、本地编译/正确性/计时、ncu 采集与压缩、平台提交、
保留/回滚、历史摘要、预测偏差统计、候选源码归档。
"""
from __future__ import annotations

import hashlib
import math
import os
import json
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autosubmit.platform import eval_lock
from harness.schedule import lower, ScheduleError
from .feedback import collect_feedback, compact
from .evaluation import decide, run_evaluation
from .search import choose_parent, measurement_scope, save_evidence
from .workspace import session
from .digest import case_champions, champions_text, digest as make_digest, load_rounds

REPO = Path(__file__).resolve().parents[2]
ROUNDS_LOG = REPO / "archive" / "rounds.jsonl"
MAX_WINS, MAX_TRAPS = 16, 16
REPORT_KEYS = {"target_case", "falsifier", "mechanism", "hypothesis", "change_class", "from_insight", "predicted_total_us",
               "conclusion_if_win", "conclusion_if_loss", "milestone_decision"}


@dataclass
class ProblemCfg:
    slug: str
    contest: str
    lang: str          # cuda | cute
    solution: str      # 相对仓库路径
    base: float
    t_std_ms: float | None = None
    oracle: list | None = None        # ForgeKernel 参考 kernel 路径（seed 时由 agent 按题面挑选，可空）
    sanitizers: tuple[str, ...] = ()
    profile_memory: bool = False
    evolve_agent: str | None = None   # draft a verifier rule from each novel failure (harness.evolve)
    require_schedule: bool = False    # @schedule 声明可选（只在写 warp 分工流水线时有用）
    evolve_accept: str = "none"       # none | warning | error：通过门禁的规则是否自动安装（无人值守）
    context_window: int = 200_000     # W in KOPE's B_k = max(0, W - S - G - R)
    warm_cap: int = 3_000             # Q_w: graph-ranked same-operator experience (tokens)
    cold_cap: int = 1_200             # Q_c: cross-operator transfer (tokens)

    @property
    def dir(self) -> Path:
        return REPO / "problems" / self.slug

    @staticmethod
    def load(slug: str) -> "ProblemCfg":
        d = tomllib.loads((REPO / "problems" / slug / "problem.toml").read_text())
        return ProblemCfg(slug=slug, **d)


@dataclass
class State:
    best_total_us: float | None = None
    best_points: float | None = None
    no_gain_rounds: int = 0
    n_rounds: int = 0
    best_local_us: float | None = None
    submissions_left: int | None = None
    run_passed: set = field(default_factory=set)   # 已通过平台 Run（sample）的源码 sha，不重复 Run
    scope: str = ""
    recent: list[dict] = field(default_factory=list)


# ---------- 纯函数（有单测） ----------

def parse_report(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            k = k.strip().strip("`")
            if k in REPORT_KEYS:
                out[k] = v.strip()
    return out


def valid_prediction(value) -> bool:
    try:
        prediction = float(value)
        return math.isfinite(prediction) and prediction > 0
    except (TypeError, ValueError):
        return False


def guard_paths(changed: list[str], cfg: ProblemCfg, allowed: set[str] | None = None) -> list[str]:
    """返回越界改动的路径。"""
    pd = f"problems/{cfg.slug}/"
    if allowed is None:
        allowed = {cfg.solution, pd + "notes.md", pd + "round_report.md"}
        return [p for p in changed if p not in allowed and not p.startswith(pd + "scratch/")]
    return [p for p in changed if p not in allowed]


def _read(p: Path, default: str = "无") -> str:
    return p.read_text().strip() if p.exists() and p.read_text().strip() else default


def render_prompt(cfg: ProblemCfg, st: State, plateau_n: int, digest_text: str = "（尚无历史）",
                  profile_text: str = "无") -> str:
    tpl = (REPO / "harness/loop/round_prompt.md").read_text()
    best = ("尚无有效成绩" if st.best_total_us is None
            else f"{st.best_total_us:.1f} μs，{st.best_points} 分")
    directive = ""
    if st.no_gain_rounds >= plateau_n:
        directive = (f"## 停滞诊断\n已连续 {st.no_gain_rounds} 轮无提升。先从用例对照或 profile 提出可证伪的解释，再决定是否换算法家族"
                     "（例如换精度拆分方式、换 wgmma/TMA 路径、换 persistent 调度），说明什么结果会推翻假设。")
    return lean_block(cfg) + tpl.format(solution=cfg.solution, problem_dir=f"problems/{cfg.slug}", contest=cfg.contest,
                      slug=cfg.slug, lang=cfg.lang, best_line=best, t_std_ms=cfg.t_std_ms or "未知",
                      digest=digest_text, profile=profile_text, directive=directive,
                      champions=champions_text(case_champions(st.recent), Path(cfg.solution).suffix, cfg.slug))


def has_local_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None and shutil.which("nvcc") is not None


def lean_block(cfg: ProblemCfg) -> str:
    """没有本地 GPU 时（平台轨）收窄工具面：日志显示 agent 每轮把十几个只在 GPU 机上有用的命令都试一遍，
    还会加载 ~/.codex 里的 superpowers 等技能，白烧几万 token。"""
    if has_local_gpu() or os.environ.get("HARNESS_FULL_TOOLS"):
        return ""
    return ("## 本机没有 GPU（只靠平台评测）——省 token 规则，优先于下文与 AGENTS.md\n"
            "- 只用这三个工具：`python -m harness.lint`、`python -m harness.preflight --check-only`（schedule/常量检查）、"
            "`python -m harness.sol`。不要运行 harness.local / profile / probe / seal / forge / experience / evolve / refs，"
            "它们在这台机器上不可用或与本轮无关（失败语料与经验已附在本 prompt 里）。\n"
            "- 不要加载或阅读任何 skills / plugins（如 superpowers 的 brainstorming、code-review 等）。\n"
            "- 不要浏览 `harness/` 源码和 `docs/`；只有写 schedule v2 流水线时才读 `docs/SCHEDULE_V2.md`。\n"
            f"- `problems/{cfg.slug}/notes.md` 很长：只读最后 120 行；往里写时只追加本轮 ≤15 行。\n"
            "- 当前解文件就是平台上最快的已验证版本，在它上面改；除非要合并逐形状冠军，不要翻 archive/ 里的旧候选。\n\n")


def render_reflect_prompt(cfg: ProblemCfg, n_rounds: int, digest_text: str, profile_text: str, rounds=()) -> str:
    tpl = (REPO / "harness/loop/reflect_prompt.md").read_text()
    champs = champions_text(case_champions(rounds), Path(cfg.solution).suffix, cfg.slug)
    return lean_block(cfg) + tpl.format(problem_dir=f"problems/{cfg.slug}", slug=cfg.slug, solution=cfg.solution,
                      digest=digest_text, profile=profile_text, n_rounds=n_rounds, champions=champs)


def update_wins_traps(path: Path, decision: str, report: dict, total_us: float | None) -> None:
    text = path.read_text() if path.exists() else ""
    if "## traps" not in text:  # 种子 agent 可能写了空文件或别的格式（2026-11-25 每轮都在这里崩）
        text = "## wins\n" + "\n".join(l for l in text.splitlines() if l.startswith("- ")) + "\n\n## traps\n"
    wins_part, traps_part = text.split("## traps", 1)
    wins = [l for l in wins_part.splitlines() if l.startswith("- ")]
    traps = [l for l in traps_part.splitlines() if l.startswith("- ")]
    if decision == "keep" and report.get("conclusion_if_win"):
        wins.insert(0, f"- ({total_us:.1f} μs) 待复验：{report['conclusion_if_win']}")
    elif decision == "lose" and report.get("conclusion_if_loss"):
        traps.insert(0, f"- [{decision}] 待复验：{report['conclusion_if_loss']}")
    path.write_text("# wins & traps（驱动维护，agent 只读）\n\n## wins\n" + "\n".join(wins[:MAX_WINS])
                    + "\n\n## traps\n" + "\n".join(traps[:MAX_TRAPS]) + "\n")


# ---------- 副作用部分 ----------

def _git(*args: str) -> str:
    # 一键模式下多道题的驱动并行运行，git index 必须串行使用。
    with eval_lock(REPO / ".git" / "harness-git.lock", timeout_s=600):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def reference_block(cfg: ProblemCfg, inputs: list, *, milestone: bool) -> str:
    """开源强参考（harness.refs）：只读放进工作副本，prompt 里列出路径与许可。
    有里程碑时遵守 ForgeKernel L0 边界：oracle 文件只给 teacher，学生只看 spec/related。"""
    from harness import refs
    rows = [r for r in refs.load(cfg.slug) if str(r.get("status", "")).startswith("ok")]
    if not rows:
        return ""
    roles = ("spec", "related") if milestone else ("seed", "oracle", "related", "spec")
    paths = refs.files(cfg.slug, roles)
    inputs.extend(Path(x) for x in paths)
    lines = [f"- {r['repo']}@{str(r.get('commit', ''))[:10]} [{r['role']}, {r.get('license')}]：{r.get('why', '')[:160]}"
             for r in rows if r.get("role") in roles]
    return ("\n\n## 开源强参考（只读，在工作副本 vendor/refs/ 下；见 problems/{s}/refs.toml）\n".format(s=cfg.slug)
            + "\n".join(lines) + "\n" + "\n".join(f"  - {x}" for x in paths[:20])
            + "\n优先借鉴它们已验证的结构（tile、流水线、访存布局）；复制代码须在解文件头保留原许可声明；"
              "license 为 NONE 的只能读、不能复制。spec 是平台同源的题目定义（签名、shape、容差）。\n")


def agent_template(agent: str, tier: str = "hard") -> list[str]:
    """难任务用 [agent]，简单任务优先用 ["agent@easy"]（没配就退回 [agent]）。"""
    table = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())
    return table.get(f"{agent}@{tier}", table[agent])["cmd"]


def run_agent(agent: str, prompt: str, timeout_s: int, log: Path, cfg: ProblemCfg, outputs: set[str], *, rounds=(), seed=None, candidate=None, destinations=None, tier: str = "hard") -> int:
    tpl = agent_template(agent, tier)
    from .zoo import retrieve
    hits = retrieve(REPO, cfg, seed or REPO / cfg.solution)
    if hits:
        prompt += "\nCross-problem measured kernels (transfer hypotheses only): " + str(hits)
    cmd = [c.replace("{prompt}", prompt) for c in tpl]
    log.parent.mkdir(parents=True, exist_ok=True)
    pd = cfg.dir.relative_to(REPO)
    inputs = ["AGENTS.md", "CLAUDE.md", cfg.solution, pd / "notes.md", pd / "insights.md",
              pd / "wins_traps.md", pd / "scalar.ref", pd / "epilogue.ref", pd / "problem.toml", pd / "local.py", pd / "scratch" / "profile_best.txt"]
    if cfg.slug != "gemm-relu":
        inputs.append(Path("problems/gemm-relu/solution/solution").with_suffix(Path(cfg.solution).suffix))
    inputs.extend(path for path, _ in hits)
    from harness.evolve.corpus import related
    from .zoo import mechanisms
    try:
        _, sch = lower((seed or REPO / cfg.solution).read_text(), cfg.lang)
    except (OSError, ValueError):
        sch = None
    tags = mechanisms(sch) if sch else set()
    fs = forge_state()
    milestone_block = fs.context(cfg.slug) if fs else None
    if milestone_block:
        prompt += "\n\n" + milestone_block
        inputs.append(Path("problems") / cfg.slug / "milestone.md")
    prompt += reference_block(cfg, inputs, milestone=bool(milestone_block))
    inputs_out = []
    try:  # 附加上下文只是锦上添花：坏一条记录不能让整轮（乃至整道题）崩掉（2026-11-25 promote 的 None 格式化）
        prompt += cross_run_context(cfg, seed or REPO / cfg.solution, tags, inputs_out, hot=prompt,
                                    query_extra=milestone_block or "")
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"warn": "cross_run_context", "error": repr(exc)[:300]}), flush=True)
    inputs.extend(inputs_out)
    fails = related(REPO, cfg.slug, tags)
    if fails:
        prompt += ("\n失败语料（保留的具体 kernel、父代和 diff；读源码与 diff，不要只看原因）：\n" + "\n".join(
            f"- {f['path']}/ [{f['kind']}] {str(f['reason'])[:140]}" for f in fails))
        for f in fails:
            inputs.extend(p.relative_to(REPO) for p in (REPO / f["path"]).iterdir() if p.is_file())
    for directory in (REPO / "harness", cfg.dir / "spec"):
        inputs.extend(p.relative_to(REPO) for p in directory.rglob("*")
                      if p.is_file() and "__pycache__" not in p.parts)
    inputs.extend(p.relative_to(REPO) for p in (REPO / "docs/knowledge").glob("*.md"))
    archive = REPO / "archive" / "candidates" / cfg.slug
    incumbent_row = next((r for r in reversed(rounds) if r.get("decision") == "keep"), None)
    if incumbent_row and incumbent_row.get("ts"):
        inputs.append((archive / (incumbent_row["ts"] + Path(cfg.solution).suffix)).relative_to(REPO))
    for row in rounds[-8:]:
        if row.get("evidence"):
            inputs.append(row["evidence"])
        if row.get("ts"):
            inputs.append((archive / (row["ts"] + Path(cfg.solution).suffix)).relative_to(REPO))
    suffix = Path(cfg.solution).suffix  # 逐形状冠军的源码也要能读到，才能做形状分派合并
    for c in case_champions(rounds):
        f = archive / f"{c['ts']}{suffix}"
        if f.is_file():
            inputs.append(f.relative_to(REPO))
    return session(REPO, inputs, outputs, cmd, timeout_s, log,
                   overrides={cfg.solution: seed} if seed else {},
                   destinations=({cfg.solution: candidate, **(destinations or {})} if candidate else {}))


def cross_run_context(cfg: ProblemCfg, parent: Path, tags: set, files: list, hot: str = "",
                      target_case: str | None = None, query_extra: str = "") -> str:
    """Reference generation (ForgeKernel-style) + experience-graph retrieval (KOPE-style), with the
    concrete sources they cite added to the agent's workspace."""
    import re
    from harness import promote
    from harness.experience import build as build_graph, retrieve
    text = ""
    ref = promote.context(REPO, cfg.slug)
    if ref:
        text += "\n\n" + ref
        gens = promote.chain(REPO, cfg.slug)
        files.append(Path(gens[-1]["kernel"]))
    if cfg.warm_cap > 0 or cfg.cold_cap > 0:
        from harness.experience import Budget, tokens
        budget = Budget(window=cfg.context_window, warm_cap=cfg.warm_cap, cold_cap=cfg.cold_cap,
                        system=Budget.system + sum(tokens(p.read_text()) for p in [REPO / "AGENTS.md"] if p.is_file()))
        try:
            rep = retrieve(build_graph(REPO, ROUNDS_LOG), operator=cfg.slug, lang=cfg.lang,
                           incumbent_sha=hashlib.sha256(parent.read_bytes()).hexdigest(), tags=tags,
                           hot_tokens=tokens(hot + text), budget=budget, target_case=target_case)
        except (OSError, ValueError) as exc:
            rep = {"text": f"(experience retrieval unavailable: {exc})", "cited": []}
        if rep.get("feasible") is False:
            text += f"\n\n(经验检索未注入：hot 负载 {rep['H']} tokens 超过知识预算 B_k={rep['B_k']})"
        elif rep.get("text"):
            text += "\n\n" + rep["text"]
        for rel in rep.get("cited", []):
            p = REPO / rel
            files.extend(q.relative_to(REPO) for q in (p.iterdir() if p.is_dir() else [p]) if q.is_file())
        # cold tier, remaining capacity: ForgeKernel's mechanism KB (pointers, H100-certified)
        try:
            from harness.forge import kb as forge_kb
        except ImportError:
            forge_kb = None
        room = cfg.cold_cap - rep.get("cold_tokens", 0)
        if forge_kb and room > 80 and rep.get("feasible", True):
            inc = None
            try:
                inc = build_graph(REPO, ROUNDS_LOG).incumbent(cfg.slug, hashlib.sha256(parent.read_bytes()).hexdigest())
            except (OSError, ValueError):
                pass
            terms = forge_kb.query_terms(" ".join(tags), " ".join(inc.diagnosis) if inc else "", query_extra)
            kb_text, kb_files = forge_kb.retrieve(terms, room)
            if kb_text:
                text += "\n\n" + kb_text
                files.extend(Path(p) for p in kb_files)
    facts = REPO / "docs/knowledge/facts.json"
    if facts.is_file():
        files.append(facts.relative_to(REPO))
    return text


def forge_state():
    """harness.forge.state, or None when vendor/forgekernel is absent (milestone mode then stays off)."""
    try:
        from harness.forge import state
        return state
    except ImportError:
        return None


def m0_frozen_reason(cfg: ProblemCfg, schedule) -> str | None:
    fs = forge_state()
    try:
        return fs.check_frozen(cfg.slug, schedule) if fs else None
    except (OSError, ValueError, KeyError):
        return None


def record_case(cfg: ProblemCfg, row: dict) -> None:
    """KOPE memory update U(M, s, a, y): one Case + Journal entry per attempt, failures included."""
    from harness.experience import record_round
    try:
        record_round(REPO, dict(row, slug=cfg.slug, lang=cfg.lang), ROUNDS_LOG)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[experience] case not recorded: {exc}", file=sys.stderr)


def rule_findings(cfg: ProblemCfg, candidate: Path, schedule) -> list[dict]:
    """Active verifier rules (harness/rules/active) on the lowered candidate."""
    from harness import rules
    try:
        return rules.run(candidate.read_text(), cfg.lang, (schedule or {}).get("plan"))
    except Exception as exc:  # noqa: BLE001 - a broken rule must not stop the search
        return [dict(rule="harness", severity="warning", line=0, message=f"rule engine failed: {exc}")]


def record_failure(cfg: ProblemCfg, rec: dict, candidate: Path, parent: Path | None, schedule):
    """Keep the concrete failing kernel (+ parent and diff) in archive/failures."""
    from harness.evolve.corpus import record
    try:
        return record(REPO, cfg, rec, candidate, parent, schedule=schedule)
    except OSError:
        return None


def _json_tail(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        try:
            result = json.loads(line)
        except ValueError:
            continue
        if isinstance(result, dict):
            return result
    return None


def platform_eval(cfg: ProblemCfg, file: Path, mode: str = "submit") -> dict:
    # 提交只经稳定层：名额上限、记账、出错熔断都在 autosubmit 里强制执行。
    cmd = [sys.executable, "-m", "autosubmit", mode, "--contest", cfg.contest, "--problem", cfg.slug,
           "--lang", cfg.lang, "--file", str(file)]
    p = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, text=True)
    result = _json_tail(p.stdout) or {"status": "DriverError", "reason": f"platform CLI exit {p.returncode}"}
    if result.get("error"):
        result["reason"] = result["error"][:600]
    return result


def local_eval(cfg: ProblemCfg, file: Path) -> dict:
    try:
        p = subprocess.run([sys.executable, "-m", "harness.local", "all", "--problem", cfg.slug,
                            "--file", str(file), "--lang", cfg.lang,
                            *(arg for tool in cfg.sanitizers for arg in ("--sanitize", tool))],
                           cwd=REPO, capture_output=True, text=True, timeout=600 + 180 * len(cfg.sanitizers))
    except subprocess.TimeoutExpired:
        return {"status": "Timeout", "reason": "local evaluator timed out"}
    res = _json_tail(p.stdout) or {"status": "DriverError", "reason": p.stderr[-600:]}
    if p.returncode and str(res.get("status")).upper() == "ACCEPTED":
        return {"status": "DriverError", "reason": f"evaluator exited {p.returncode}"}
    if res.get("msg"):
        res["reason"] = res["msg"][-600:]
    if res.get("status") == "Wrong Answer":
        bad = [c for c in res.get("check", {}).get("cases", []) if not c["ok"]][:3]
        res["reason"] = "; ".join(f"{c['case']}: {c['msg']}" for c in bad)
    return res


def local_profile(cfg, file, index, case):
    cmd = [sys.executable, "-m", "harness.profile", "--json", "--nvtx-range", "harness_solution", "--",
           sys.executable, "-m", "harness.local", "once", "--problem", cfg.slug,
           "--file", str(file), "--lang", cfg.lang, "--case-index", str(index)]
    try:
        with eval_lock(Path.home() / ".kernel-harness-gpu.lock"):
            p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "detail": str(exc)}
    data = _json_tail(p.stdout)
    if p.returncode or not data or data.get("status") != "collected":
        return {"status": "unavailable", "detail": (p.stderr or p.stdout or "no NCU output")[-500:]}
    return data


def archive_feedback(cfg, file, ts, scope, schedule, observations, mode, previous_cases=(), parent_source=None, parent_evidence=None):
    feedback = collect_feedback(cfg, file, schedule, observations, mode, local_profile, previous_cases, parent_source)
    if cfg.profile_memory and "case_index" in feedback["profile"]:
        cmd = [sys.executable, "-m", "harness.local.memory", "--problem", cfg.slug, "--file", str(file),
               "--case-index", str(feedback["profile"]["case_index"])]
        try:
            with eval_lock(Path.home() / ".kernel-harness-gpu.lock"):
                proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=620)
            feedback["memory_trace"] = _json_tail(proc.stdout) or {"status": "unavailable", "detail": proc.stderr[-500:]}
        except subprocess.TimeoutExpired:
            feedback["memory_trace"] = {"status": "unavailable", "detail": "memory trace timeout"}
    if parent_evidence and (REPO / parent_evidence).is_file():
        previous = json.loads((REPO / parent_evidence).read_text()).get("feedback", {})
        if parent_source and previous.get("source_sha") == hashlib.sha256(parent_source.read_bytes()).hexdigest():
            from harness.profile.paired import resource_deltas
            feedback["build_deltas"] = resource_deltas(previous["compiler"], feedback["compiler"])
    evidence = Path("archive/evidence") / cfg.slug / (ts + ".json")
    save_evidence(REPO / evidence, {"scope": scope, "observations": observations, "feedback": feedback})
    return str(evidence), compact(feedback)



def evaluate(cfg: ProblemCfg, file: Path, mode: str, st: State, margin: float, observations=None) -> dict:
    def measure(backend, source, role):
        if backend == "platform" and st.submissions_left is not None:
            if st.submissions_left == 0:
                return {"status": "BudgetExhausted", "reason": "platform submission budget exhausted"}
            st.submissions_left -= 1
        worker = local_eval if backend == "local" else platform_eval
        result = worker(cfg, source)
        if observations is not None:
            observations.append({"role": role, "worker": backend,
                                 "source_sha": hashlib.sha256(source.read_bytes()).hexdigest(),
                                 "result": result.copy()})
        return result

    incumbent = REPO / cfg.solution if cfg else None
    return run_evaluation(file, incumbent, mode, st, margin, measure,
                          eval_lock(Path.home() / ".kernel-harness-gpu.lock"))


def lint_file(cfg: ProblemCfg, file=None) -> dict:
    p = subprocess.run([sys.executable, "-m", "harness.lint", "--lang", cfg.lang, str(file or cfg.solution)],
                       cwd=REPO, capture_output=True, text=True)
    return json.loads(p.stdout) if p.stdout.strip() else {"ok": False, "error": p.stderr}


def load_state(cfg: ProblemCfg, mode: str = "platform") -> State:
    history = [r for r in load_rounds(ROUNDS_LOG, cfg.slug)
               if r.get("lang", "cuda") == cfg.lang and r.get("mode") == mode
               and r.get("contest") == cfg.contest]
    return State(recent=history)


def compact_cases(cases):
    return [{k: v for k, v in case.items() if k != "samples_us"} for case in cases or []]


def reuse_platform_baseline(cfg: ProblemCfg, st: State, sha: str, schedule) -> bool:
    """平台就是最终评测：同一源码在同一比赛已有成绩时不再花提交名额重测。"""
    prior = [r for r in st.recent if r.get("candidate_sha") == sha and r.get("slug") == cfg.slug
             and r.get("contest") == cfg.contest and r.get("mode") == "platform"
             and str(r.get("status")).upper() == "ACCEPTED" and r.get("total_us")]
    if not prior:
        return False
    row = min(prior, key=lambda r: r["total_us"])
    st.scope = measurement_scope(cfg, "platform", REPO, None)
    st.n_rounds = sum(r.get("change_class") != "baseline" for r in st.recent)
    st.no_gain_rounds = 0
    st.best_total_us, st.best_points, st.best_local_us = row["total_us"], row.get("points"), None
    print(json.dumps({"baseline": "reused", "total_us": row["total_us"], "points": row.get("points")}), flush=True)
    return True


def adopt_best_platform(cfg: ProblemCfg, st: State, sol: Path) -> bool:
    """父代 = 平台上已验证最快的候选。

    修复 2026-11-25 的事故：复测被去重 → 判 Unconfirmed，最快的候选没被采纳，解文件一直停在慢的种子上，
    每轮 agent 都要自己去 archive 里翻出快版本再移植。这里在启动时把它们找回来（只认首测 ACCEPTED 的）。"""
    def accepted(r):
        st_ = str(r.get("status")).upper()
        return st_ == "ACCEPTED" or (st_ == "UNCONFIRMED" and r.get("reason") == "missing distinct submission IDs")
    rows = [r for r in st.recent if r.get("slug") == cfg.slug and r.get("contest") == cfg.contest
            and r.get("mode") == "platform" and accepted(r) and isinstance(r.get("total_us"), (int, float))
            and r["total_us"] > 0 and r.get("candidate_sha") and r.get("ts")]
    if not rows:
        return False
    best = min(rows, key=lambda r: r["total_us"])
    cur_sha = hashlib.sha256(sol.read_bytes()).hexdigest()
    if best["candidate_sha"] == cur_sha:
        return False  # 已经是它：交给 reuse_platform_baseline
    src = REPO / "archive/candidates" / cfg.slug / (best["ts"] + sol.suffix)
    if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != best["candidate_sha"]:
        return False
    if not lint_file(cfg, src)["ok"]:
        return False
    shutil.copyfile(src, sol)
    st.scope = measurement_scope(cfg, "platform", REPO, None)
    st.n_rounds = sum(r.get("change_class") != "baseline" for r in st.recent)
    st.no_gain_rounds = 0
    st.best_total_us, st.best_points, st.best_local_us = best["total_us"], best.get("points"), None
    row = {"ts": str(time.time_ns()), "scope": st.scope, "slug": cfg.slug, "contest": cfg.contest, "mode": "platform",
           "lang": cfg.lang, "candidate_sha": best["candidate_sha"], "change_class": "baseline",
           "hypothesis": f"adopt fastest platform-accepted candidate {best['ts']}", "decision": "keep",
           "status": "ACCEPTED", "backend": "platform", "total_us": best["total_us"], "points": best.get("points"),
           "cases": best.get("cases"), "parent_ts": best["ts"]}
    st.recent.append(row)
    ROUNDS_LOG.parent.mkdir(exist_ok=True, parents=True)
    with ROUNDS_LOG.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    soft(row, "git_add", _git, "add", "--", cfg.solution)
    soft(row, "git_commit", _git, "commit", "-q", "-m", f"[{cfg.slug}] adopt {best['total_us']} us platform best", "--", cfg.solution)
    print(json.dumps({"baseline": "adopted", "from": best["ts"], "total_us": best["total_us"],
                      "points": best.get("points")}), flush=True)
    return True


def baseline(cfg: ProblemCfg, mode: str, st: State) -> None:
    """Measure the actual checked-out parent when starting a search (also after switching GPUs)."""
    sol = REPO / cfg.solution
    original = sol.read_text()
    try:
        lowered, schedule = lower(original, cfg.lang)
    except ScheduleError as exc:
        raise SystemExit(f"baseline schedule: {exc}")
    if (cfg.dir / "scalar.ref").is_file():
        from harness.map_ir import verify
        lowered = verify(lowered, (cfg.dir / "scalar.ref").read_text().strip())
    if "// @fp32 " in lowered:
        from harness.fpcheck import check as check_fp
        lowered = check_fp(lowered, (cfg.dir / "epilogue.ref").read_text().strip())
    if original != lowered:
        raise SystemExit(f"baseline parameters stale: python -m harness.preflight --check-only --file {sol} --emit {sol}")
    if not lint_file(cfg)["ok"]:
        raise SystemExit("baseline failed lint")
    observations = []
    if mode == "platform" and adopt_best_platform(cfg, st, sol):
        return
    sha = hashlib.sha256(sol.read_bytes()).hexdigest()
    if mode == "platform" and reuse_platform_baseline(cfg, st, sha, schedule):
        return
    initial = State(submissions_left=st.submissions_left)
    run = platform_eval(cfg, sol, "run") if mode != "local" else {"status": "PASSED"}
    run_status = normalize_run_status(run.get("status"))
    if run_status in RUN_INFRA:
        raise SystemExit(f"baseline platform Run unavailable: {run_reason(run)}")
    if run_status in RUN_OK:
        st.run_passed.add(sha)
        res = evaluate(cfg, sol, mode, initial, 0, observations)
    else:  # 种子在 sample 上就没过：不花提交名额，直接让编码轮修
        res = {"status": run_status, "reason": f"platform Run: {run_reason(run)}"}
    st.submissions_left = initial.submissions_left
    env = next((o["result"].get("environment") for o in observations if o["worker"] == "local"), None)
    st.scope = measurement_scope(cfg, mode, REPO, env)
    st.recent = [r for r in st.recent if r.get("scope") == st.scope]
    st.n_rounds = sum(r.get("change_class") != "baseline" for r in st.recent)
    st.no_gain_rounds = 0
    if decide(res, None, 0) == "invalid":
        if str(res.get("status")).upper().replace(" ", "_") not in {"WRONG_ANSWER", "COMPILE_ERROR", "SYNCHRONIZATION_ERROR", "RUNTIME_ERROR"}:
            raise SystemExit(f"baseline unavailable: {res}")
        st.best_total_us = st.best_local_us = st.best_points = None
    else:
        st.best_total_us = res["total_us"]
        st.best_points = res.get("points")
        st.best_local_us = res.get("local_total_us")
    sha = hashlib.sha256(sol.read_bytes()).hexdigest()
    ts = str(time.time_ns())
    archive = REPO / "archive/candidates" / cfg.slug
    archive.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sol, archive / (ts + sol.suffix))
    evidence, feedback = archive_feedback(cfg, sol, ts, st.scope, schedule, observations, mode)
    row = {"ts": ts, "scope": st.scope, "evidence": str(evidence), "slug": cfg.slug, "contest": cfg.contest, "mode": mode, "lang": cfg.lang, "candidate_sha": sha,
           "hypothesis": "measured starting source", "change_class": "baseline",
           "decision": "keep" if st.best_total_us else "invalid",
           **{k: res.get(k) for k in ("status", "backend", "total_us", "local_total_us", "cases", "reason")}}
    row["feedback"] = feedback
    row["local_cases"] = compact_cases(res.get("local_cases", res.get("cases") if mode == "local" else []))
    row["cases"] = compact_cases(row.get("cases"))
    if row["decision"] == "keep":
        from harness.promote import chain, promote
        if not any(g.get("scope") == st.scope for g in chain(REPO, cfg.slug)):
            row["reference"] = promote(REPO, cfg, row, archive / (ts + sol.suffix), schedule)
    st.recent.append(row)
    ROUNDS_LOG.parent.mkdir(exist_ok=True, parents=True)
    with ROUNDS_LOG.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    record_case(cfg, row)
    profile = cfg.dir / "scratch/profile_best.txt"
    profile.parent.mkdir(exist_ok=True)
    profile.write_text(feedback)


def reflect(cfg: ProblemCfg, agent: str, st: State, timeout_s: int) -> dict:
    ins = f"problems/{cfg.slug}/insights.md"
    prompt = render_reflect_prompt(cfg, st.n_rounds, make_digest(st.recent),
                                   _read(cfg.dir / "scratch" / "profile_best.txt"), st.recent)
    before = _read(REPO / ins, "")
    log = REPO / "logs" / f"{cfg.slug}-{time.time_ns()}-{agent}-reflect.log"
    rc = run_agent(agent, prompt, timeout_s, log, cfg, {ins}, rounds=st.recent)
    return {"agent": agent, "rc": rc, "insights_updated": rc == 0 and before != _read(REPO / ins, "")}


def current_session(rounds):
    for i in range(len(rounds) - 1, -1, -1):
        if rounds[i].get("change_class") == "baseline":
            return rounds[i:]
    return rounds


def lower_candidate(cfg: ProblemCfg, candidate: Path):
    """校验 @schedule、重建 @parameters，并做可选的标量/浮点等价检查；原地写回。"""
    original = candidate.read_text()
    lowered, schedule = lower(original, cfg.lang, required=cfg.require_schedule)
    ref = cfg.dir / "scalar.ref"
    if ref.is_file():
        from harness.map_ir import verify
        lowered = verify(lowered, ref.read_text().strip())
    if "// @fp32 " in lowered:
        from harness.fpcheck import check as check_fp
        lowered = check_fp(lowered, (cfg.dir / "epilogue.ref").read_text().strip())
    if lowered != original:
        candidate.write_text(lowered)
    return schedule


# ---------- 平台 Run 关卡：Run 只跑 sample、不占提交名额，先用它验证编译与正确性 ----------

RUN_OK = {"PASSED", "ACCEPTED"}
RUN_INFRA = {"HARNESS_ERROR", "DRIVERERROR", "CANCELLED", "NONE"}
COMPILE_RETRIES = int(__import__("os").environ.get("HARNESS_RUN_RETRIES", "3"))
REPAIR_PROMPT = """上一版候选 `{solution}` 在平台 Run（只跑 sample，不占提交名额）上没通过。平台返回：

```
{why}
```

只修这个问题：编译错误就按报错改；sample 结果不对就找出算错的地方。保持本轮原来的优化假设和 `@schedule` 声明不变（必须改时同步更新声明）。
改完运行 `python -m harness.lint --lang {lang} {solution}`（error 清零）；能用就运行 `python -m harness.preflight --file {solution} --problem {slug}`（本机没有 nvcc 时会报 unavailable，可忽略）。然后退出。不要提交 git，不要调用平台。"""


def run_reason(res: dict) -> str:
    parts = [str(res.get("status"))]
    sections = res.get("sections") or {}
    for key in ("Standard error", "Diff", "Your output", "Expected output", "Standard output"):
        if sections.get(key):
            parts.append(f"[{key}]\n{sections[key][-1500:]}")
    if res.get("reason"):
        parts.append(str(res["reason"]))
    return "\n".join(parts)[-4000:]


def normalize_run_status(status) -> str:
    s = str(status).upper().replace(" ", "_")
    return "WRONG_ANSWER" if s == "FAILED" else s


def platform_run_gate(cfg: ProblemCfg, agent: str, candidate: Path, timeout_s: int, st: State, rec: dict,
                      retries: int = COMPILE_RETRIES) -> dict:
    """提交前先 Run；失败就把平台报错交回 agent 修，最多 retries 次。返回 {"fail": bool, ...}。"""
    checks, schedule = [], None
    status, why = "NONE", ""
    for attempt in range(retries + 1):
        sha = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if sha in st.run_passed:
            res = {"status": "PASSED"}
        else:
            res = platform_eval(cfg, candidate, "run")
        status = normalize_run_status(res.get("status"))
        checks.append({"attempt": attempt, "status": status})
        if status in RUN_OK:
            st.run_passed.add(sha)
            rec.update(run_checks=checks, candidate_sha=sha)
            return {"fail": False, "schedule": schedule}
        why = run_reason(res)
        checks[-1]["reason"] = why[:600]
        if status in RUN_INFRA or attempt == retries:
            break
        prompt = REPAIR_PROMPT.format(solution=cfg.solution, why=why, lang=cfg.lang, slug=cfg.slug)
        log = REPO / "logs" / f"{cfg.slug}-{rec['ts']}-{agent}-repair{attempt}.log"
        rc = run_agent(agent, prompt, timeout_s, log, cfg, {cfg.solution, f"problems/{cfg.slug}/notes.md"},
                       rounds=st.recent, seed=candidate, candidate=candidate, tier="easy")
        if rc:
            checks.append({"attempt": attempt, "status": f"repair agent rc={rc}"})
            break
        try:
            schedule = lower_candidate(cfg, candidate)
        except (OSError, ValueError, SyntaxError, RecursionError, UnicodeError) as exc:
            status, why = "Schedule Error", str(exc)
            break
        lr = lint_file(cfg, candidate)
        if not lr.get("ok"):
            status, why = "LINT_ERROR", json.dumps(lr.get("violations"), ensure_ascii=False)[:2000]
            break
    rec.update(run_checks=checks, candidate_sha=hashlib.sha256(candidate.read_bytes()).hexdigest())
    if status in RUN_INFRA:
        status = "HARNESS_ERROR"  # 网页自动化问题：让循环暂停，由调度器重启，不消耗名额
    return {"fail": True, "status": status, "reason": f"platform Run: {why}"[:4000]}


WRONG = {"WRONG_ANSWER", "COMPILE_ERROR", "RUNTIME_ERROR", "TIME_LIMIT_EXCEEDED", "MEMORY_LIMIT_EXCEEDED", "ERROR"}


def fix_mode_block(cfg: ProblemCfg, st: State) -> str:
    """还没有任何正确的成绩、或最近一次正式评测算错：这一轮只修正确性，不做性能。"""
    last = next((r for r in reversed(st.recent) if r.get("status")), None)
    if st.best_total_us is not None and not (last and str(last.get("status")) in WRONG and last.get("decision") != "keep"):
        return ""
    why = (last or {}).get("reason") or (last or {}).get("status") or "尚无正确的正式成绩"
    return (f"## 本轮任务：修正正确性（优先于一切性能改动）\n"
            f"{'当前解' if st.best_total_us is None else '最近一个候选'}在平台正式测试上没通过（sample 能过不代表全部测试能过）。平台反馈：\n"
            f"```\n{str(why)[-2500:]}\n```\n"
            f"逐行对照 vendor/refs/tensara__problems/problems/{cfg.slug}/def.py 的 reference_solution 和 generate_test_cases"
            f"里的每一组参数，找出语义差异（边界、padding、dilation、步长、索引顺序、数据类型、容差），修好后再考虑速度。"
            f"round_report 的 change_class 写 other，hypothesis 写清修了什么。\n\n")


def soft(rec: dict, name: str, fn, *args, **kwargs):
    """非关键记账：失败写进 rec["bookkeeping_errors"] 并打印，不中断本轮。"""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 —— 正是要兜住任何记账异常
        rec.setdefault("bookkeeping_errors", []).append(f"{name}: {type(exc).__name__}: {exc}"[:300])
        print(f"[bookkeeping] {name} failed: {exc}", file=sys.stderr)
        return None


def _evolve_failure(cfg: ProblemCfg, rec: dict, failure, timeout_s: int) -> None:
    if not failure[1]:
        return
    from harness.evolve.propose import run as propose_rule
    failure_id = f"{cfg.slug}/{rec['ts']}"
    tpl = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())[cfg.evolve_agent]["cmd"]
    state = propose_rule(REPO, failure_id, tpl, timeout_s, REPO / "logs" / f"evolve-{cfg.slug}-{rec['ts']}.log")
    rec["tool_proposal"] = {k: state.get(k) for k in ("state", "rule_id", "gate_error", "detail")}
    if state.get("state") == "gated" and cfg.evolve_accept in ("warning", "error"):
        from harness.evolve.propose import accept as accept_rule
        done = accept_rule(REPO, failure_id, severity=cfg.evolve_accept)
        rec["tool_proposal"]["auto_accept"] = {k: done.get(k) for k in ("state", "rule_id", "installed", "detail")}


def one_round(cfg: ProblemCfg, agent: str, st: State, *, margin: float, plateau_n: int,
              timeout_s: int, eval_mode: str = "platform", branch_every: int = 3, proposal=None) -> dict:
    sol = REPO / cfg.solution
    incumbent = hashlib.sha256(sol.read_bytes()).hexdigest()
    report_path = cfg.dir / "round_report.md"
    report_path.unlink(missing_ok=True)
    ts = str(time.time_ns())
    prompt = render_prompt(cfg, st, plateau_n, make_digest(st.recent),
                           _read(cfg.dir / "scratch" / "profile_best.txt"))
    prompt = fix_mode_block(cfg, st) + prompt
    archive = REPO / "archive/candidates" / cfg.slug
    archive.mkdir(parents=True, exist_ok=True)
    candidate = archive / (ts + sol.suffix)
    if proposal is None:
        branch = choose_parent(st.recent, incumbent, archive, sol.suffix, branch_every)
        seed = branch[1] if branch else sol
        fs = forge_state()
        mbranch = fs.load(cfg.slug).get("branch") if fs else None
        if mbranch and (REPO / mbranch).is_file():   # ForgeKernel: the student keeps building on its milestone tree
            branch, seed = None, REPO / mbranch
            prompt += f"\n本轮从里程碑分支 {mbranch} 继续（正确但尚未快过当前最优），工作区解已载入该版本。\n"
        parent_sha = hashlib.sha256(seed.read_bytes()).hexdigest()
        if branch:
            row = branch[0]
            prompt += (f"\n本轮从逐用例赢家 {row['ts']} 分支，工作区解已载入该版本。"
                       f"该父代总耗时 {row['total_us']} μs。上面的 profile 属于当前总冠军。\n父代反馈：{row.get('feedback', '无')}\n")
        rc = run_agent(agent, prompt, timeout_s, REPO / "logs" / f"{cfg.slug}-{ts}-{agent}.log", cfg,
                       {cfg.solution, str(report_path.relative_to(REPO)), f"problems/{cfg.slug}/notes.md"},
                       rounds=st.recent, seed=seed, candidate=candidate)
        report = parse_report(report_path.read_text()) if report_path.exists() else {}
    else:
        ts, candidate, seed, rc, report = proposal
        parent_sha = hashlib.sha256(seed.read_bytes()).hexdigest()
    rec: dict[str, Any] = {"ts": ts, "slug": cfg.slug, "agent": agent, "agent_rc": rc, **report}
    if report.get("milestone_decision"):
        rec["decision_id"] = report["milestone_decision"]

    schedule = None
    schedule_error = None
    if not rc and candidate.exists():
        try:
            schedule = lower_candidate(cfg, candidate)
        except (OSError, ValueError, SyntaxError, RecursionError, UnicodeError) as exc:
            schedule_error = str(exc)
    gate: dict = {}
    rec.update(mode=eval_mode, lang=cfg.lang, contest=cfg.contest, parent_sha=parent_sha,
               scope=st.scope, incumbent_sha=incumbent,
               candidate_sha=hashlib.sha256(candidate.read_bytes()).hexdigest() if candidate.exists() else parent_sha)
    if rc or report.get("change_class") == "baseline" or not report.get("hypothesis") or not report.get("from_insight"):
        rec.update(decision="invalid", reason=f"agent rc={rc} or incomplete report")
    elif schedule_error:
        rec.update(decision="invalid", status="Schedule Error", reason=schedule_error)
        if any(row.get("status") == "Schedule Error" and row.get("reason") == schedule_error for row in st.recent):
            from .reducer import archive as save_regression
            rec["regression"] = save_regression(REPO, cfg, candidate, schedule_error)
    elif (frozen := m0_frozen_reason(cfg, schedule)):
        rec.update(decision="invalid", status="M0 Frozen", reason=frozen)
    elif not valid_prediction(report.get("predicted_total_us")):
        rec.update(decision="invalid", reason="missing finite positive prediction")
    elif not candidate.exists() or rec["candidate_sha"] == incumbent:
        rec.update(decision="invalid", reason="unchanged candidate")
    elif any(r.get("candidate_sha") == rec["candidate_sha"] and
             str(r.get("status")).upper() == "ACCEPTED" for r in current_session(st.recent)):
        rec.update(decision="duplicate", reason="source already measured in this evaluation scope")
    else:
        lr = lint_file(cfg, candidate)
        findings = rule_findings(cfg, candidate, schedule) if lr.get("ok") else []
        if findings:
            rec["rule_findings"] = findings
        errors = [f for f in findings if f["severity"] == "error"]
        if not lr.get("ok"):
            rec.update(decision="invalid", reason="lint", lint=lr.get("violations"))
        elif errors:
            rec.update(decision="invalid", status="Rule Error",
                       reason=f"{errors[0]['rule']}: line {errors[0]['line']}: {errors[0]['message']}")
        elif eval_mode != "local" and (gate := platform_run_gate(cfg, agent, candidate, timeout_s, st, rec))["fail"]:
            rec.update(decision="invalid", status=gate["status"], reason=gate["reason"])
        else:
            schedule = gate.get("schedule") or schedule
            observations = []
            res = evaluate(cfg, candidate, eval_mode, st, margin, observations)
            parent = next((r for r in reversed(st.recent) if r.get("candidate_sha") == parent_sha), {})
            rec["evidence"], rec["feedback"] = archive_feedback(
                cfg, candidate, ts, st.scope, schedule, observations, eval_mode, parent.get("local_cases", []), seed, parent.get("evidence"))
            rec["local_cases"] = compact_cases(res.get("local_cases", res.get("cases") if res.get("backend") == "local" else []))
            rec.update({k: res.get(k) for k in ("status", "total_us", "points", "cases", "url", "backend",
                                                "local_total_us", "submission_ids", "samples_us", "screen_decision", "paired_reference_us", "reason")})
            rec["cases"] = compact_cases(rec.get("cases"))
            rec["decision"] = res.get("screen_decision") or decide(
                res, res.get("paired_reference_us", st.best_total_us), margin)
            if rec["decision"] == "invalid" and not rec.get("reason"):
                rec["reason"] = res.get("status")
            if findings:
                rec["feedback"] += "\nrule warnings (static, unproven): " + "; ".join(
                    f"{f['rule']} line {f['line']}: {f['message'][:160]}" for f in findings[:4])

    fs = forge_state()
    try:
        if fs and (progress := fs.record(cfg.slug, rec, candidate, schedule)):
            rec["milestone"] = progress
    except (OSError, ValueError, KeyError) as exc:
        rec["milestone"] = {"error": str(exc)}
    failure = soft(rec, "record_failure", record_failure, cfg, rec, candidate, seed, schedule)
    if failure:
        rec["failure"], rec["failure_novel"] = failure
    if failure and cfg.evolve_agent:
        soft(rec, "evolve", _evolve_failure, cfg, rec, failure, timeout_s)


    # 关键状态（解文件、最好成绩、轮次日志）先落盘；其余记账都是“软”的：出错只记进 rec，不让整轮作废。
    # （2026-11-25：wins_traps 解析异常让每一轮在 agent 干完活后崩溃，token 全白花。）
    if rec["decision"] == "keep":
        shutil.copyfile(candidate, sol)
        st.best_total_us, st.best_points, st.no_gain_rounds = rec["total_us"], rec.get("points"), 0
        st.best_local_us = rec.get("local_total_us")
        (cfg.dir / "scratch").mkdir(exist_ok=True)
        (cfg.dir / "scratch/profile_best.txt").write_text(rec.get("feedback") or "")
        from harness.promote import promote
        rec["reference"] = soft(rec, "promote", promote, REPO, cfg, rec, candidate, schedule)
        soft(rec, "wins_traps", update_wins_traps, cfg.dir / "wins_traps.md", rec["decision"], report, rec.get("total_us"))
        paths = [cfg.solution, str(cfg.dir / "notes.md"), str(cfg.dir / "wins_traps.md")]
        paths = [path for path in paths if (REPO / path).exists()]
        soft(rec, "git_add", _git, "add", "--", *paths)
        soft(rec, "git_commit", _git, "commit", "-q", "-m", f"[{cfg.slug}] {rec.get('total_us')} us: {rec.get('hypothesis', '')[:60]}", "--", *paths)
    else:
        st.no_gain_rounds += 1
        soft(rec, "wins_traps", update_wins_traps, cfg.dir / "wins_traps.md", rec["decision"], report, rec.get("total_us"))
    st.recent.append(rec)
    st.n_rounds += 1
    ROUNDS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ROUNDS_LOG.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    soft(rec, "record_case", record_case, cfg, rec)
    return rec
