"""模型无关的优化循环驱动（在 agent 外运行）。

每轮：渲染指令 → 启动 agent（claude / codex / 任意 CLI）→ 守卫（只允许改白名单路径）→ lint
→ 平台评测（platform_exec 子进程）→ 保留/回滚 → 记录 archive/rounds.jsonl 与 wins_traps.md。
"""
from __future__ import annotations

import json
import sys
import shutil
import subprocess
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[2]
ROUNDS_LOG = REPO / "archive" / "rounds.jsonl"
MAX_WINS, MAX_TRAPS = 16, 16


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
    recent: list[dict] = field(default_factory=list)


# ---------- 纯函数（有单测） ----------

def parse_report(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            k = k.strip().strip("`")
            if k in {"hypothesis", "change_class", "lab_file", "conclusion_if_win", "conclusion_if_loss"}:
                out[k] = v.strip()
    return out


def guard_paths(changed: list[str], cfg: ProblemCfg) -> list[str]:
    """返回越界改动的路径。"""
    pd = f"problems/{cfg.slug}/"
    allowed = {cfg.solution, pd + "notes.md", pd + "round_report.md"}
    return [p for p in changed if p not in allowed and not p.startswith(pd + "scratch/")]


def decide(result: dict, best_total_us: float | None, margin: float) -> str:
    """keep / tie / lose / invalid。margin 是相对噪声带（平台约 ±8%，单次比较用 3–5%）。"""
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


def render_prompt(cfg: ProblemCfg, st: State, plateau_n: int) -> str:
    tpl = (REPO / "harness/loop/round_prompt.md").read_text()
    best = ("尚无有效成绩" if st.best_total_us is None
            else f"{st.best_total_us:.1f} μs，{st.best_points} 分")
    recent = "\n".join(
        f"- [{r['decision']}] {r.get('total_us', '-')} μs | {r.get('change_class', '')} | {r.get('hypothesis', '')[:120]}"
        for r in reversed(st.recent[-6:])) or "- （无）"
    directive = ""
    if st.no_gain_rounds >= plateau_n:
        directive = (f"## 强制换路线\n已连续 {st.no_gain_rounds} 轮无提升。本轮必须换一个**不同的算法家族/结构**"
                     "（例如换 tile 策略为 persistent、换精度拆分方式、换 wgmma/TMA 路径），不要继续微调参数。")
    return tpl.format(solution=cfg.solution, problem_dir=f"problems/{cfg.slug}", contest=cfg.contest,
                      slug=cfg.slug, lang=cfg.lang, best_line=best, t_std_ms=cfg.t_std_ms or "未知",
                      recent=recent, directive=directive)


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
    out = _git("status", "--porcelain")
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


def platform_eval(cfg: ProblemCfg, file: Path, mode: str = "submit") -> dict:
    cmd = [sys.executable, "-m", "harness.platform_exec", mode, "--contest", cfg.contest, "--problem", cfg.slug,
           "--lang", cfg.lang, "--file", str(file)]
    if mode == "submit" and cfg.contest.startswith("practice"):
        cmd.append("--no-confirm")  # 练习赛自动提交；正式赛由 platform_exec 要求人工确认
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.strip().startswith("{")]
    return json.loads(lines[-1]) if lines else {"status": "DriverError", "stderr": p.stderr[-2000:]}


def run_lab(cfg: ProblemCfg, lab: Path) -> dict:
    """在平台 Run 实验文件，把 LAB 行解析后写入 scratch/lab_results.md，供下一轮 agent 读取。"""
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


def lint_file(cfg: ProblemCfg) -> dict:
    p = subprocess.run([sys.executable, "-m", "harness.lint", "--lang", cfg.lang, cfg.solution],
                       cwd=REPO, capture_output=True, text=True)
    return json.loads(p.stdout) if p.stdout.strip() else {"ok": False, "error": p.stderr}


def load_state(cfg: ProblemCfg) -> State:
    st = State()
    if ROUNDS_LOG.exists():
        for line in ROUNDS_LOG.read_text().splitlines():
            r = json.loads(line)
            if r.get("slug") != cfg.slug:
                continue
            st.recent.append(r)
            if r["decision"] == "keep":
                st.best_total_us, st.best_points, st.no_gain_rounds = r["total_us"], r.get("points"), 0
            else:
                st.no_gain_rounds += 1
    return st


def one_round(cfg: ProblemCfg, agent: str, st: State, *, margin: float, plateau_n: int,
              timeout_s: int, evaluator: Callable[[ProblemCfg, Path], dict] = platform_eval) -> dict:
    sol = REPO / cfg.solution
    backup = sol.with_suffix(sol.suffix + ".best")
    if sol.exists() and not backup.exists():
        shutil.copy(sol, backup)
    before = set(changed_paths())  # 只追究本轮 agent 新产生的改动
    report_path = cfg.dir / "round_report.md"
    report_path.unlink(missing_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    rc = run_agent(agent, render_prompt(cfg, st, plateau_n), timeout_s, REPO / "logs" / f"{cfg.slug}-{ts}-{agent}.log")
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
            res = evaluator(cfg, sol)
            rec.update(status=res.get("status"), total_us=res.get("total_us"), points=res.get("points"),
                       cases=res.get("cases"), url=res.get("url"))
            rec["decision"] = decide(res, st.best_total_us, margin)

    if rec["decision"] == "keep":
        shutil.copy(sol, backup)
        _git("add", cfg.solution, str(cfg.dir / "notes.md"), str(cfg.dir / "wins_traps.md"))
        _git("commit", "-q", "-m", f"[{cfg.slug}] {rec.get('total_us')} us: {rec.get('hypothesis', '')[:60]}")
        st.best_total_us, st.best_points, st.no_gain_rounds = rec["total_us"], rec.get("points"), 0
    else:
        if backup.exists():
            shutil.copy(backup, sol)
        st.no_gain_rounds += 1
    update_wins_traps(cfg.dir / "wins_traps.md", rec["decision"], report, rec.get("total_us"))
    st.recent.append(rec)
    ROUNDS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ROUNDS_LOG.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec
