"""模型无关的自进化优化循环（驱动在 agent 外运行）。

token 只花在两类 agent 会话上：
  编码轮：按 insights.md 选一条假设 → 改解文件 → 写 round_report.md
  反思轮：读历史摘要 + ncu 摘要 + 代码 → 重写 insights.md（证据 → 机制 → 排序假设）
其余全部是脚本（零 token）：守卫、lint、本地编译/正确性/计时、ncu 采集与压缩、平台提交、
保留/回滚、历史摘要、预测偏差统计、候选源码归档。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .digest import digest as make_digest, load_rounds

REPO = Path(__file__).resolve().parents[2]
ROUNDS_LOG = REPO / "archive" / "rounds.jsonl"
MAX_WINS, MAX_TRAPS = 16, 16
REPORT_KEYS = {"hypothesis", "change_class", "lab_file", "from_insight", "predicted_total_us",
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


def guard_paths(changed: list[str], cfg: ProblemCfg, allowed: set[str] | None = None) -> list[str]:
    """返回越界改动的路径。"""
    pd = f"problems/{cfg.slug}/"
    if allowed is None:
        allowed = {cfg.solution, pd + "notes.md", pd + "round_report.md"}
        return [p for p in changed if p not in allowed and not p.startswith(pd + "scratch/")]
    return [p for p in changed if p not in allowed]


def decide(result: dict, best_total_us: float | None, margin: float) -> str:
    """keep / tie / lose / invalid。margin 是相对噪声带。"""
    if result.get("status") != "Accepted" or not result.get("total_us"):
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
        directive = (f"## 强制换路线\n已连续 {st.no_gain_rounds} 轮无提升。本轮必须换一个**不同的算法家族/结构**"
                     "（例如换精度拆分方式、换 wgmma/TMA 路径、换 persistent 调度），不要继续微调参数。")
    return tpl.format(solution=cfg.solution, problem_dir=f"problems/{cfg.slug}", contest=cfg.contest,
                      slug=cfg.slug, lang=cfg.lang, best_line=best, t_std_ms=cfg.t_std_ms or "未知",
                      digest=digest_text, profile=profile_text, directive=directive)


def render_reflect_prompt(cfg: ProblemCfg, n_rounds: int, digest_text: str, profile_text: str) -> str:
    tpl = (REPO / "harness/loop/reflect_prompt.md").read_text()
    return tpl.format(problem_dir=f"problems/{cfg.slug}", slug=cfg.slug, solution=cfg.solution,
                      digest=digest_text, profile=profile_text, n_rounds=n_rounds)


def update_wins_traps(path: Path, decision: str, report: dict, total_us: float | None) -> None:
    text = path.read_text() if path.exists() else "# wins & traps（驱动维护，agent 只读）\n\n## wins\n\n## traps\n"
    wins_part, traps_part = text.split("## traps", 1)
    wins = [l for l in wins_part.splitlines() if l.startswith("- ")]
    traps = [l for l in traps_part.splitlines() if l.startswith("- ")]
    if decision == "keep" and report.get("conclusion_if_win"):
        wins.insert(0, f"- ({total_us:.1f} μs) {report['conclusion_if_win']}")
    elif decision in ("lose", "tie", "invalid") and report.get("conclusion_if_loss"):
        traps.insert(0, f"- [{decision}] {report['conclusion_if_loss']}")
    path.write_text("# wins & traps（驱动维护，agent 只读）\n\n## wins\n" + "\n".join(wins[:MAX_WINS])
                    + "\n\n## traps\n" + "\n".join(traps[:MAX_TRAPS]) + "\n")


# ---------- 副作用部分 ----------

def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def changed_paths() -> list[str]:
    out = _git("status", "--porcelain", "--untracked-files=all")
    return [l[3:].strip() for l in out.splitlines() if l.strip()]


def run_agent(agent: str, prompt: str, timeout_s: int, log: Path) -> int:
    tpl = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())[agent]["cmd"]
    cmd = [c.replace("{prompt}", prompt) for c in tpl]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        try:
            return subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            f.write("\n[driver] agent timeout\n")
            return 124


def _json_tail(stdout: str) -> dict | None:
    lines = [l for l in stdout.splitlines() if l.strip().startswith("{")]
    return json.loads(lines[-1]) if lines else None


def platform_eval(cfg: ProblemCfg, file: Path, mode: str = "submit") -> dict:
    cmd = [sys.executable, "-m", "harness.platform_exec", mode, "--contest", cfg.contest, "--problem", cfg.slug,
           "--lang", cfg.lang, "--file", str(file)]
    if mode == "submit" and cfg.contest.startswith("practice"):
        cmd.append("--no-confirm")  # 练习赛自动提交；正式赛由 platform_exec 要求人工确认
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    return _json_tail(p.stdout) or {"status": "DriverError", "stderr": p.stderr[-2000:]}


def local_eval(cfg: ProblemCfg, file: Path) -> dict:
    p = subprocess.run([sys.executable, "-m", "harness.local", "all", "--problem", cfg.slug, "--file", str(file)],
                       cwd=REPO, capture_output=True, text=True)
    res = _json_tail(p.stdout) or {"status": "DriverError", "stderr": p.stderr[-2000:]}
    if res.get("status") == "Wrong Answer":
        bad = [c for c in res.get("check", {}).get("cases", []) if not c["ok"]][:3]
        res["reason"] = "; ".join(f"{c['case']}: {c['msg']}" for c in bad)
    return res


def local_profile(cfg: ProblemCfg, file: Path) -> str:
    p = subprocess.run([sys.executable, "-m", "harness.profile", "--", sys.executable, "-m", "harness.local", "once",
                        "--problem", cfg.slug, "--file", str(file)], cwd=REPO, capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else f"（profile 失败：{p.stderr.strip()[-300:]}）"


def evaluate(cfg: ProblemCfg, file: Path, mode: str, best_total_us: float | None, margin: float) -> dict:
    """mode: local | platform | local+platform（本地先筛，本地赢了才上平台）。"""
    if mode == "platform":
        return platform_eval(cfg, file)
    res = local_eval(cfg, file)
    res["backend"] = "local"
    if mode == "local+platform" and decide(res, best_total_us, margin) == "keep":
        plat = platform_eval(cfg, file)
        plat["backend"], plat["local_total_us"] = "platform", res.get("total_us")
        return plat
    return res


def lint_file(cfg: ProblemCfg) -> dict:
    p = subprocess.run([sys.executable, "-m", "harness.lint", "--lang", cfg.lang, cfg.solution],
                       cwd=REPO, capture_output=True, text=True)
    return json.loads(p.stdout) if p.stdout.strip() else {"ok": False, "error": p.stderr}


def load_state(cfg: ProblemCfg) -> State:
    st = State()
    for r in load_rounds(ROUNDS_LOG, cfg.slug):
        st.recent.append(r)
        st.n_rounds += 1
        if r["decision"] == "keep":
            st.best_total_us, st.best_points, st.no_gain_rounds = r["total_us"], r.get("points"), 0
        else:
            st.no_gain_rounds += 1
    return st


def reflect(cfg: ProblemCfg, agent: str, st: State, timeout_s: int) -> dict:
    """反思轮：只允许改 insights.md。"""
    before = set(changed_paths())
    prompt = render_reflect_prompt(cfg, st.n_rounds, make_digest(st.recent),
                                   _read(cfg.dir / "scratch" / "profile_best.txt"))
    ts = time.strftime("%Y%m%d-%H%M%S")
    rc = run_agent(agent, prompt, timeout_s, REPO / "logs" / f"{cfg.slug}-{ts}-{agent}-reflect.log")
    ins = f"problems/{cfg.slug}/insights.md"
    bad = guard_paths(sorted(set(changed_paths()) - before), cfg, allowed={ins})
    tracked = set(_git("ls-files").splitlines())
    if bad and [b for b in bad if b in tracked]:
        _git("checkout", "--", *[b for b in bad if b in tracked])
    return {"ts": ts, "agent": agent, "rc": rc, "guard": bad, "insights_updated": (REPO / ins).exists()}


def one_round(cfg: ProblemCfg, agent: str, st: State, *, margin: float, plateau_n: int,
              timeout_s: int, eval_mode: str = "platform") -> dict:
    sol = REPO / cfg.solution
    backup = sol.with_suffix(sol.suffix + ".best")
    if sol.exists() and not backup.exists():
        shutil.copy(sol, backup)
    before = set(changed_paths())  # 只追究本轮 agent 新产生的改动
    report_path = cfg.dir / "round_report.md"
    report_path.unlink(missing_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    prompt = render_prompt(cfg, st, plateau_n, make_digest(st.recent),
                           _read(cfg.dir / "scratch" / "profile_best.txt"))
    rc = run_agent(agent, prompt, timeout_s, REPO / "logs" / f"{cfg.slug}-{ts}-{agent}.log")
    report = parse_report(report_path.read_text()) if report_path.exists() else {}
    rec: dict[str, Any] = {"ts": ts, "slug": cfg.slug, "agent": agent, "agent_rc": rc, **report}

    lab = report.get("lab_file", "").strip()
    if lab and lab not in ("-", "none") and (REPO / lab).is_file() and lab.startswith(f"problems/{cfg.slug}/scratch/"):
        rec["lab"] = run_lab(cfg, REPO / lab)

    bad = guard_paths(sorted(set(changed_paths()) - before), cfg)
    if bad:
        tracked = set(_git("ls-files").splitlines())
        to_restore = [b for b in bad if b in tracked]
        if to_restore:
            _git("checkout", "--", *to_restore)
        rec.update(decision="invalid", reason=f"guard: {bad}")
    else:
        lr = lint_file(cfg)
        if not lr.get("ok"):
            rec.update(decision="invalid", reason="lint", lint=lr.get("violations"))
        else:
            cand_dir = REPO / "archive" / "candidates" / cfg.slug
            cand_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(sol, cand_dir / f"{ts}{sol.suffix}")
            res = evaluate(cfg, sol, eval_mode, st.best_total_us, margin)
            rec.update({k: res.get(k) for k in ("status", "total_us", "points", "cases", "url", "backend",
                                                "local_total_us", "reason")})
            rec["decision"] = decide(res, st.best_total_us, margin)
            if rec["decision"] == "invalid" and not rec.get("reason"):
                rec["reason"] = res.get("status")

    if rec["decision"] == "keep":
        shutil.copy(sol, backup)
        if eval_mode != "platform":  # 有本地 GPU：给新最优做 ncu 摘要，下一轮/反思轮使用
            (cfg.dir / "scratch").mkdir(exist_ok=True)
            (cfg.dir / "scratch" / "profile_best.txt").write_text(local_profile(cfg, sol))
        update_wins_traps(cfg.dir / "wins_traps.md", rec["decision"], report, rec.get("total_us"))
        _git("add", cfg.solution, str(cfg.dir / "notes.md"), str(cfg.dir / "wins_traps.md"))
        _git("commit", "-q", "-m", f"[{cfg.slug}] {rec.get('total_us')} us: {rec.get('hypothesis', '')[:60]}")
        st.best_total_us, st.best_points, st.no_gain_rounds = rec["total_us"], rec.get("points"), 0
    else:
        if backup.exists():
            shutil.copy(backup, sol)
        st.no_gain_rounds += 1
        update_wins_traps(cfg.dir / "wins_traps.md", rec["decision"], report, rec.get("total_us"))
    st.recent.append(rec)
    st.n_rounds += 1
    ROUNDS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ROUNDS_LOG.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def run_lab(cfg: ProblemCfg, lab: Path) -> dict:
    """在平台 Run 实验文件，把 LAB 行解析后写入 scratch/lab_results.md，供下一轮读取。"""
    from harness.runlab.parse import parse_lab_stdout
    res = platform_eval(cfg, lab, mode="run")
    recs = parse_lab_stdout(res.get("stdout", "") or "")
    out = cfg.dir / "scratch" / "lab_results.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(f"\n## {time.strftime('%H:%M:%S')} {lab.name} status={res.get('status')}\n")
        for r in recs:
            f.write("- " + " ".join(f"{k}={v}" for k, v in r.items()) + "\n")
    return {"status": res.get("status"), "n_records": len(recs)}
