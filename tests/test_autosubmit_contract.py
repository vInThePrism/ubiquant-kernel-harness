"""稳定提交层与实现层之间的契约（autosubmit/CONTRACT.md）。实现层怎么改，这些都必须保持通过。"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

from autosubmit import budget, hooks

ROOT = Path(__file__).resolve().parents[1]


def test_stable_layer_never_imports_implementation():
    for f in (ROOT / "autosubmit").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any(n == "harness" or n.startswith("harness.") for n in names), f


def test_hooks_render_and_drop_empty_optional(tmp_path, monkeypatch):
    cmd = hooks.command("search", contest="c", slug="s", agents="codex", agent="codex", teacher="claude",
                        lang="cuda", rounds=5, allowance=7, target_us=None)
    assert cmd[:3] == [sys.executable, "-m", "harness.loop"] and "7" in cmd
    assert not any(a.startswith("--target-us") for a in cmd)  # 排名计分：不设封顶停止
    hk = tmp_path / "hooks.toml"
    hk.write_text('x = ["a", "?--t={target_us}"]')
    monkeypatch.setattr(hooks, "HOOKS", hk)
    assert hooks.command("x", target_us=None) == ["a"] and hooks.command("x", target_us="12.5") == ["a", "--t=12.5"]


def _help(module):
    return subprocess.run([sys.executable, "-m", module, "--help"], cwd=ROOT, capture_output=True, text=True).stdout


def test_implementation_still_accepts_hook_arguments():
    loop = _help("harness.loop")
    for flag in ("--problem", "--agent", "--lang", "--rounds", "--max-submissions", "--target-us",
                 "--evolve", "--evolve-accept", "--auto-distill", "--teacher-agent", "--reflect-agent"):
        assert flag in loop, flag
    seed = _help("harness.loop.init_problem")
    for flag in ("--agent", "--lang", "--skip-fetch", "--scout-agent"):
        assert flag in seed, flag


def test_lint_hook_exit_codes(tmp_path):
    bad = tmp_path / "bad.cu"
    bad.write_text('#include <thrust/sort.h>\nextern "C" void solution(float* a) { std::sort(a, a); }\n')
    assert subprocess.run(hooks.command("lint", lang="cuda", file=str(bad)), cwd=ROOT, capture_output=True).returncode != 0


def test_budget_refusals(tmp_path):
    log, lim = tmp_path / "r.jsonl", tmp_path / "lim.json"
    rows = [{"cmd": "submit", "contest": "c", "problem": "a", "status": "ACCEPTED"}] * 2
    log.write_text("\n".join(json.dumps(r) for r in rows))
    assert budget.refusal("c", "a", log, lim) is None  # 没有上限文件：不设限
    budget.write_limits({"contest": "c", "total": 10, "per_problem": {"a": 2, "b": 5}}, lim)
    assert "a" in budget.refusal("c", "a", log, lim) and budget.refusal("c", "b", log, lim) is None
    budget.write_limits({"contest": "c", "total": 2, "per_problem": {}}, lim)
    assert budget.refusal("c", "b", log, lim)
    log.write_text("\n".join(json.dumps({"cmd": "submit", "contest": "c", "problem": "b", "status": "HARNESS_ERROR"})
                             for _ in range(3)))
    budget.write_limits({"contest": "c", "total": 99, "per_problem": {}, "session_start": 0}, lim)
    assert "出错" in budget.refusal("c", "b", log, lim)
    assert budget.refusal("other", "b", log, lim) is None


def test_submit_cli_refuses_over_budget_without_browser(tmp_path):
    log, lim, hk = tmp_path / "r.jsonl", tmp_path / "lim.json", tmp_path / "hooks.toml"
    log.write_text(json.dumps({"cmd": "submit", "contest": "practice-x", "problem": "a", "status": "ACCEPTED"}))
    budget.write_limits({"contest": "practice-x", "total": 1, "per_problem": {}}, lim)
    hk.write_text("")  # 不跑 lint
    src = tmp_path / "s.cu"
    src.write_text('extern "C" void solution() {}\n')
    env = dict(os.environ, AUTOSUBMIT_LIMITS=str(lim), AUTOSUBMIT_HOOKS=str(hk),
               IQUEST_LOCK_FILE=str(tmp_path / "lock"))
    p = subprocess.run([sys.executable, "-m", "autosubmit", "submit", "--contest", "practice-x", "--problem", "a",
                        "--lang", "cuda", "--file", str(src), "--log", str(log)],
                       cwd=ROOT, capture_output=True, text=True, env=env)
    assert p.returncode == 1 and json.loads(p.stdout.splitlines()[-1])["status"] == "BUDGET_EXHAUSTED"
    assert len(log.read_text().splitlines()) == 1  # 被拒不记账


def test_identical_source_is_never_submitted_twice(tmp_path):
    log, lim, hk = tmp_path / "r.jsonl", tmp_path / "lim.json", tmp_path / "hooks.toml"
    src = tmp_path / "s.cu"
    src.write_text('extern "C" void solution() {}\n')
    import hashlib
    sha = hashlib.sha256(src.read_text().encode()).hexdigest()[:16]
    log.write_text(json.dumps({"cmd": "submit", "contest": "practice-x", "problem": "a", "status": "WRONG_ANSWER",
                               "code_sha256": sha, "reason": "diff"}))
    hk.write_text("")
    env = dict(os.environ, AUTOSUBMIT_LIMITS=str(lim), AUTOSUBMIT_HOOKS=str(hk), IQUEST_LOCK_FILE=str(tmp_path / "lock"))
    p = subprocess.run([sys.executable, "-m", "autosubmit", "submit", "--contest", "practice-x", "--problem", "a",
                        "--lang", "cuda", "--file", str(src), "--log", str(log)], cwd=ROOT, capture_output=True, text=True, env=env)
    out = json.loads(p.stdout.splitlines()[-1])
    assert out["cached"] and out["status"] == "WRONG_ANSWER" and len(log.read_text().splitlines()) == 1


def test_repeat_only_for_accepted_and_bounded(tmp_path):
    import hashlib
    log = tmp_path / "r.jsonl"
    sha = "a" * 16
    ok = {"cmd": "submit", "contest": "c", "problem": "p", "status": "ACCEPTED", "code_sha256": sha}
    log.write_text(json.dumps(ok))
    assert budget.repeat_refusal("c", "p", sha, 2, log) is None
    log.write_text(json.dumps(ok) + "\n" + json.dumps(ok))
    assert "上限" in budget.repeat_refusal("c", "p", sha, 2, log)
    log.write_text(json.dumps({**ok, "status": "WRONG_ANSWER"}))
    assert "非 ACCEPTED" in budget.repeat_refusal("c", "p", sha, 5, log)
    # CLI：带 --repeat 但已到上限时仍返回缓存结果、不碰浏览器、不记账
    src = tmp_path / "s.cu"
    src.write_text('extern "C" void solution() {}\n')
    real = hashlib.sha256(src.read_text().encode()).hexdigest()[:16]
    log.write_text(json.dumps({**ok, "code_sha256": real, "problem": "a", "contest": "practice-x"}))
    hk = tmp_path / "hooks.toml"
    hk.write_text("")
    env = dict(os.environ, AUTOSUBMIT_LIMITS=str(tmp_path / "lim.json"), AUTOSUBMIT_HOOKS=str(hk),
               IQUEST_LOCK_FILE=str(tmp_path / "lock"))
    p = subprocess.run([sys.executable, "-m", "autosubmit", "submit", "--contest", "practice-x", "--problem", "a",
                        "--lang", "cuda", "--file", str(src), "--log", str(log), "--repeat", "1"],
                       cwd=ROOT, capture_output=True, text=True, env=env)
    out = json.loads(p.stdout.splitlines()[-1])
    assert out["cached"] and out["repeat_refused"] and len(log.read_text().splitlines()) == 1


def test_two_phase_budget(tmp_path, monkeypatch):
    from autosubmit import orchestrator as orch
    log = tmp_path / "r.jsonl"
    rows = [{"cmd": "submit", "contest": "c", "problem": "a", "status": "ACCEPTED", "total_us": 10.0, "points": 1500}] * 2 \
         + [{"cmd": "submit", "contest": "c", "problem": "b", "status": "ACCEPTED", "total_us": 99.0, "points": 500}] * 4
    log.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(orch, "RESULTS", log)
    monkeypatch.setattr(orch, "target_us", lambda s: 20.0)
    monkeypatch.setattr(budget, "LIMITS", tmp_path / "lim.json")
    monkeypatch.setattr(budget, "write_limits", lambda *a, **k: None)
    r = orch.Runner("c", ["a", "b", "c3"], 100, ["codex"], 1, 2, "cuda", per_problem=10)
    assert r.phase1()
    assert r.cap("a") == 2                      # 满分题暂停
    assert r.cap("b") == 10 + 8 // 2            # a 剩下的 8 次平分给 b、c3
    rows = [dict(x, total_us=10.0) for x in rows]
    log.write_text("\n".join(json.dumps(x) for x in rows))
    r.done["c3"] = "x"
    assert not r.phase1() and r.cap("a") == 10   # 全部满分：第二阶段恢复每题上限
