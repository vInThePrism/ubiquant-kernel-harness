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
import json
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.platform_exec.executor import eval_lock
from .workspace import session
from .digest import case_champions, champions_text, digest as make_digest, load_rounds

REPO = Path(__file__).resolve().parents[2]
ROUNDS_LOG = REPO / "archive" / "rounds.jsonl"
MAX_WINS, MAX_TRAPS = 16, 16
REPORT_KEYS = {"hypothesis", "change_class", "from_insight", "predicted_total_us",
               "conclusion_if_win", "conclusion_if_loss"}


@dataclass
class ProblemCfg:
    slug: str
    contest: str
    lang: str          # cuda | cute
    solution: str      # 相对仓库路径
    base: float
    t_std_ms: float | None = None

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


def decide(result: dict, best_total_us: float | None, margin: float) -> str:
    """keep / tie / lose / invalid。margin 是相对噪声带。"""
    t = result.get("total_us")
    if (str(result.get("status")).upper() != "ACCEPTED" or type(t) not in (int, float)
            or not math.isfinite(t) or t <= 0):
        return "invalid"
    if best_total_us is None:
        return "keep"
    r = result["total_us"] / best_total_us
    if r < 1 - margin:
        return "keep"
    if r <= 1 + margin:
        return "tie"
    return "lose"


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
    return tpl.format(solution=cfg.solution, problem_dir=f"problems/{cfg.slug}", contest=cfg.contest,
                      slug=cfg.slug, lang=cfg.lang, best_line=best, t_std_ms=cfg.t_std_ms or "未知",
                      digest=digest_text, profile=profile_text, directive=directive,
                      champions=champions_text(case_champions(load_rounds(ROUNDS_LOG, cfg.slug)), Path(cfg.solution).suffix, cfg.slug))


def render_reflect_prompt(cfg: ProblemCfg, n_rounds: int, digest_text: str, profile_text: str) -> str:
    tpl = (REPO / "harness/loop/reflect_prompt.md").read_text()
    champs = champions_text(case_champions(load_rounds(ROUNDS_LOG, cfg.slug)), Path(cfg.solution).suffix, cfg.slug)
    return tpl.format(problem_dir=f"problems/{cfg.slug}", slug=cfg.slug, solution=cfg.solution,
                      digest=digest_text, profile=profile_text, n_rounds=n_rounds, champions=champs)


def update_wins_traps(path: Path, decision: str, report: dict, total_us: float | None) -> None:
    text = path.read_text() if path.exists() else "# wins & traps（驱动维护，agent 只读）\n\n## wins\n\n## traps\n"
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
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def run_agent(agent: str, prompt: str, timeout_s: int, log: Path, cfg: ProblemCfg, outputs: set[str]) -> int:
    tpl = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())[agent]["cmd"]
    cmd = [c.replace("{prompt}", prompt) for c in tpl]
    log.parent.mkdir(parents=True, exist_ok=True)
    pd = cfg.dir.relative_to(REPO)
    inputs = ["AGENTS.md", "CLAUDE.md", cfg.solution, pd / "notes.md", pd / "insights.md",
              pd / "wins_traps.md", pd / "problem.toml", pd / "local.py", pd / "scratch" / "profile_best.txt"]
    for directory in (REPO / "harness", cfg.dir / "spec"):
        inputs.extend(p.relative_to(REPO) for p in directory.rglob("*")
                      if p.is_file() and "__pycache__" not in p.parts)
    archive = REPO / "archive" / "candidates" / cfg.slug
    inputs.extend(p.relative_to(REPO) for p in sorted(archive.glob("*"))[-8:])
    suffix = Path(cfg.solution).suffix  # 逐形状冠军的源码也要能读到，才能做形状分派合并
    for c in case_champions(load_rounds(ROUNDS_LOG, cfg.slug)):
        f = archive / f"{c['ts']}{suffix}"
        if f.is_file():
            inputs.append(f.relative_to(REPO))
    return session(REPO, inputs, outputs, cmd, timeout_s, log)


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
    cmd = [sys.executable, "-m", "harness.platform_exec", mode, "--contest", cfg.contest, "--problem", cfg.slug,
           "--lang", cfg.lang, "--file", str(file)]
    p = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, text=True)
    result = _json_tail(p.stdout) or {"status": "DriverError", "reason": f"platform CLI exit {p.returncode}"}
    if result.get("error"):
        result["reason"] = result["error"][:600]
    return result


def local_eval(cfg: ProblemCfg, file: Path) -> dict:
    try:
        p = subprocess.run([sys.executable, "-m", "harness.local", "all", "--problem", cfg.slug,
                            "--file", str(file), "--lang", cfg.lang], cwd=REPO, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return {"status": "Timeout", "reason": "local evaluator exceeded 600 seconds"}
    res = _json_tail(p.stdout) or {"status": "DriverError", "reason": p.stderr[-600:]}
    if p.returncode and str(res.get("status")).upper() == "ACCEPTED":
        return {"status": "DriverError", "reason": f"evaluator exited {p.returncode}"}
    if res.get("msg"):
        res["reason"] = res["msg"][-600:]
    if res.get("status") == "Wrong Answer":
        bad = [c for c in res.get("check", {}).get("cases", []) if not c["ok"]][:3]
        res["reason"] = "; ".join(f"{c['case']}: {c['msg']}" for c in bad)
    return res


def local_profile(cfg: ProblemCfg, file: Path, cases: list) -> str:
    if not cases:
        return "无本地逐用例计时，无法选择 profile shape"
    index, case = max(enumerate(cases), key=lambda item: item[1]["median_us"])
    cmd = [sys.executable, "-m", "harness.profile", "--nvtx-range", "harness_solution", "--",
           sys.executable, "-m", "harness.local", "once", "--problem", cfg.slug,
           "--file", str(file), "--lang", cfg.lang, "--case-index", str(index)]
    try:
        with eval_lock(Path.home() / ".kernel-harness-gpu.lock"):
            p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return "profile timeout"
    summary = p.stdout.strip() if p.returncode == 0 else f"（profile 失败：{p.stderr.strip()[-300:]}）"
    return f"shape={case['name']} (case {index})\n{summary}"


def evaluate(cfg: ProblemCfg, file: Path, mode: str, st: State, margin: float) -> dict:
    if mode != "platform":
        with eval_lock(Path.home() / ".kernel-harness-gpu.lock"):
            local = local_eval(cfg, file)
            local["backend"] = "local"
            if mode == "local" and decide(local, st.best_total_us, margin) == "keep" and st.best_total_us:
                # B-A-A-B. Each sample runs the trusted checker and all performance cases.
                parent = REPO / cfg.solution
                a1 = local_eval(cfg, parent)
                a2 = local_eval(cfg, parent)
                b2 = local_eval(cfg, file)
                samples = [local, a1, a2, b2]
                if any(decide(x, None, margin) == "invalid" for x in samples):
                    failure = next(x for x in samples if decide(x, None, margin) == "invalid")
                    return {"status": "Unconfirmed", "backend": "local",
                            "reason": f"paired recheck: {failure.get('reason') or failure.get('status')}"}
                local = max((local, b2), key=lambda x: x["total_us"]).copy()
                local["backend"] = "local"
                local["samples_us"] = [x["total_us"] for x in samples]
                local["paired_reference_us"] = min(a1["total_us"], a2["total_us"])
            if mode == "local" or decide(local, st.best_local_us, margin) == "invalid":
                return local
            gate = decide(local, st.best_local_us, margin)
            if gate != "keep":
                return {**local, "screen_decision": gate}
    result = platform_eval(cfg, file)
    result["backend"] = "platform"
    if mode == "local+platform":
        result["local_total_us"] = local["total_us"]
        result["local_cases"] = local.get("cases", [])
    # Only spend a second slot on a provisional improvement. Preserve both observations.
    if st.best_total_us and decide(result, st.best_total_us, margin) == "keep":
        repeat = platform_eval(cfg, file)
        result["submission_ids"] = [result.get("submission_id"), repeat.get("submission_id")]
        result["samples_us"] = [result.get("total_us"), repeat.get("total_us")]
        if not repeat.get("submission_id") or not result.get("submission_id") or result["submission_id"] == repeat["submission_id"]:
            result.update(status="Unconfirmed", reason="missing distinct submission IDs")
        elif decide(repeat, st.best_total_us, margin) == "invalid":
            result.update(status="Unconfirmed", reason=str(repeat.get("status")))
        elif repeat["total_us"] >= result["total_us"]:
            result.update({k: repeat.get(k) for k in ("total_us", "points", "cases", "url")})
    return result


def lint_file(cfg: ProblemCfg) -> dict:
    p = subprocess.run([sys.executable, "-m", "harness.lint", "--lang", cfg.lang, cfg.solution],
                       cwd=REPO, capture_output=True, text=True)
    return json.loads(p.stdout) if p.stdout.strip() else {"ok": False, "error": p.stderr}


def load_state(cfg: ProblemCfg, mode: str = "platform") -> State:
    st = State()
    for r in load_rounds(ROUNDS_LOG, cfg.slug):
        if r.get("lang", "cuda") != cfg.lang:
            continue
        if r.get("mode") != mode or r.get("contest") != cfg.contest:
            continue
        st.recent.append(r)
        if r.get("change_class") == "baseline":
            continue
        st.n_rounds += 1
        if r["decision"] == "keep":
            st.best_total_us, st.best_points, st.no_gain_rounds = r["total_us"], r.get("points"), 0
            st.best_local_us = r.get("local_total_us")
        else:
            st.no_gain_rounds += 1
    return st


def baseline(cfg: ProblemCfg, mode: str, st: State) -> None:
    """Measure the actual checked-out parent when starting a search (also after switching GPUs)."""
    sol = REPO / cfg.solution
    if not lint_file(cfg)["ok"]:
        raise SystemExit("baseline failed lint")
    res = evaluate(cfg, sol, mode, State(), 0)
    if decide(res, None, 0) == "invalid":
        if str(res.get("status")).upper().replace(" ", "_") not in {"WRONG_ANSWER", "COMPILE_ERROR"}:
            raise SystemExit(f"baseline unavailable: {res}")
        st.best_total_us = st.best_local_us = st.best_points = None
    else:
        st.best_total_us = res["total_us"]
        st.best_points = res.get("points")
        st.best_local_us = res.get("local_total_us")
    sha = hashlib.sha256(sol.read_bytes()).hexdigest()
    row = {"slug": cfg.slug, "contest": cfg.contest, "mode": mode, "lang": cfg.lang, "candidate_sha": sha,
           "hypothesis": "measured starting source", "change_class": "baseline",
           "decision": "keep" if st.best_total_us else "invalid",
           **{k: res.get(k) for k in ("status", "backend", "total_us", "local_total_us", "cases", "reason")}}
    st.recent.append(row)
    ROUNDS_LOG.parent.mkdir(exist_ok=True, parents=True)
    with ROUNDS_LOG.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    profile = cfg.dir / "scratch/profile_best.txt"
    profile.parent.mkdir(exist_ok=True)
    profile.write_text(local_profile(cfg, sol, res.get("local_cases", res.get("cases")) or []) if mode != "platform" and st.best_total_us else "无")


def reflect(cfg: ProblemCfg, agent: str, st: State, timeout_s: int) -> dict:
    ins = f"problems/{cfg.slug}/insights.md"
    prompt = render_reflect_prompt(cfg, st.n_rounds, make_digest(st.recent),
                                   _read(cfg.dir / "scratch" / "profile_best.txt"))
    before = _read(REPO / ins, "")
    log = REPO / "logs" / f"{cfg.slug}-{time.time_ns()}-{agent}-reflect.log"
    rc = run_agent(agent, prompt, timeout_s, log, cfg, {ins})
    return {"agent": agent, "rc": rc, "insights_updated": rc == 0 and before != _read(REPO / ins, "")}


def one_round(cfg: ProblemCfg, agent: str, st: State, *, margin: float, plateau_n: int,
              timeout_s: int, eval_mode: str = "platform") -> dict:
    sol = REPO / cfg.solution
    parent = sol.read_bytes()
    parent_sha = hashlib.sha256(parent).hexdigest()
    report_path = cfg.dir / "round_report.md"
    report_path.unlink(missing_ok=True)
    ts = str(time.time_ns())
    prompt = render_prompt(cfg, st, plateau_n, make_digest(st.recent),
                           _read(cfg.dir / "scratch" / "profile_best.txt"))
    rc = run_agent(agent, prompt, timeout_s, REPO / "logs" / f"{cfg.slug}-{ts}-{agent}.log", cfg,
                   {cfg.solution, str(report_path.relative_to(REPO)), f"problems/{cfg.slug}/notes.md"})
    report = parse_report(report_path.read_text()) if report_path.exists() else {}
    rec: dict[str, Any] = {"ts": ts, "slug": cfg.slug, "agent": agent, "agent_rc": rc, **report}

    rec.update(mode=eval_mode, lang=cfg.lang, contest=cfg.contest, parent_sha=parent_sha,
               candidate_sha=hashlib.sha256(sol.read_bytes()).hexdigest())
    if rc or not report.get("hypothesis") or not report.get("from_insight"):
        rec.update(decision="invalid", reason=f"agent rc={rc} or incomplete report")
    elif not valid_prediction(report.get("predicted_total_us")):
        rec.update(decision="invalid", reason="missing finite positive prediction")
    elif parent == sol.read_bytes():
        rec.update(decision="invalid", reason="unchanged candidate")
    else:
        lr = lint_file(cfg)
        if not lr.get("ok"):
            rec.update(decision="invalid", reason="lint", lint=lr.get("violations"))
        else:
            cand_dir = REPO / "archive" / "candidates" / cfg.slug
            cand_dir.mkdir(parents=True, exist_ok=True)
            candidate = cand_dir / f"{ts}{sol.suffix}"
            shutil.copy(sol, candidate)
            sol.write_bytes(parent)
            res = evaluate(cfg, candidate, eval_mode, st, margin)
            rec.update({k: res.get(k) for k in ("status", "total_us", "points", "cases", "url", "backend",
                                                "local_total_us", "submission_ids", "samples_us", "screen_decision", "paired_reference_us", "reason")})
            rec["decision"] = res.get("screen_decision") or decide(
                res, res.get("paired_reference_us", st.best_total_us), margin)
            if rec["decision"] == "invalid" and not rec.get("reason"):
                rec["reason"] = res.get("status")

    if rec["decision"] == "keep":
        shutil.copyfile(candidate, sol)
        st.best_local_us = rec.get("local_total_us")
        if eval_mode != "platform":  # 有本地 GPU：给新最优做 ncu 摘要，下一轮/反思轮使用
            (cfg.dir / "scratch").mkdir(exist_ok=True)
            (cfg.dir / "scratch" / "profile_best.txt").write_text(local_profile(cfg, sol, res.get("local_cases", res.get("cases")) or []))
        update_wins_traps(cfg.dir / "wins_traps.md", rec["decision"], report, rec.get("total_us"))
        paths = [cfg.solution, str(cfg.dir / "notes.md"), str(cfg.dir / "wins_traps.md")]
        _git("add", "--", *paths)
        _git("commit", "-q", "-m", f"[{cfg.slug}] {rec.get('total_us')} us: {rec.get('hypothesis', '')[:60]}", "--", *paths)
        st.best_total_us, st.best_points, st.no_gain_rounds = rec["total_us"], rec.get("points"), 0
    else:
        sol.write_bytes(parent)
        st.no_gain_rounds += 1
        update_wins_traps(cfg.dir / "wins_traps.md", rec["decision"], report, rec.get("total_us"))
    st.recent.append(rec)
    st.n_rounds += 1
    ROUNDS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ROUNDS_LOG.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec
