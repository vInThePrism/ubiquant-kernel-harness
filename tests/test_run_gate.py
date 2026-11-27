"""平台 Run 关卡：Run 不占提交名额，提交前先用它验证编译与 sample 正确性，失败交回 agent 修。"""
from pathlib import Path

from harness.loop import driver
from tests.test_evolve import SEED


def setup(tmp_path, monkeypatch, runs, repair_source=None):
    monkeypatch.setattr(driver, "REPO", tmp_path)
    monkeypatch.setattr(driver, "ROUNDS_LOG", tmp_path / "archive/rounds.jsonl")
    monkeypatch.setattr(driver, "_git", lambda *a: None)
    cfg = driver.ProblemCfg("gemm-relu", "practice-x", "cuda", "problems/gemm-relu/solution/solution.cu", 100)
    cfg.dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / cfg.solution).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / cfg.solution).write_text(SEED.read_text())
    monkeypatch.setattr(driver, "render_prompt", lambda *a: "")
    monkeypatch.setattr(driver, "lint_file", lambda *a: {"ok": True})
    monkeypatch.setattr(driver, "archive_feedback", lambda *a, **k: ("archive/evidence/x.json", "fb"))
    calls = {"run": 0, "submit": 0, "repair": 0}

    def platform_eval(cfg, file, mode="submit"):
        calls[mode] += 1
        return runs.pop(0)
    monkeypatch.setattr(driver, "platform_eval", platform_eval)

    def agent(agent, prompt, *args, candidate, **kwargs):
        if "Run" in prompt and "没通过" in prompt:
            calls["repair"] += 1
            candidate.write_text(candidate.read_text() + f"// fix {calls['repair']}\n")
        else:
            candidate.write_text(SEED.read_text() + "// faster\n")
            (cfg.dir / "round_report.md").write_text("hypothesis: try\nfrom_insight: H0\npredicted_total_us: 10")
        return 0
    monkeypatch.setattr(driver, "run_agent", agent)

    def evaluate(cfg, file, mode, st, margin, obs):
        calls["submit"] += 1
        return {"status": "ACCEPTED", "total_us": 50.0, "backend": "platform"}
    monkeypatch.setattr(driver, "evaluate", evaluate)
    return cfg, calls


def test_compile_error_is_repaired_before_any_submission(tmp_path, monkeypatch):
    runs = [{"status": "COMPILE_ERROR", "sections": {"Standard error": "error: identifier x undefined"}},
            {"status": "PASSED"}]
    cfg, calls = setup(tmp_path, monkeypatch, runs)
    rec = driver.one_round(cfg, "fake", driver.State(best_total_us=100.0), margin=.01, plateau_n=3, timeout_s=30)
    assert calls == {"run": 2, "submit": 1, "repair": 1}
    assert rec["decision"] == "keep" and [c["status"] for c in rec["run_checks"]] == ["COMPILE_ERROR", "PASSED"]


def test_persistent_failure_never_submits(tmp_path, monkeypatch):
    runs = [{"status": "Failed", "sections": {"Diff": "row 0"}}] * 4
    cfg, calls = setup(tmp_path, monkeypatch, list(runs))
    rec = driver.one_round(cfg, "fake", driver.State(best_total_us=100.0), margin=.01, plateau_n=3, timeout_s=30)
    assert calls["submit"] == 0 and calls["run"] == 4 and calls["repair"] == 3
    assert rec["decision"] == "invalid" and rec["status"] == "WRONG_ANSWER" and "platform Run" in rec["reason"]


def test_run_infrastructure_error_pauses_without_repair(tmp_path, monkeypatch):
    cfg, calls = setup(tmp_path, monkeypatch, [{"status": "HARNESS_ERROR", "error": "timeout"}])
    rec = driver.one_round(cfg, "fake", driver.State(best_total_us=100.0), margin=.01, plateau_n=3, timeout_s=30)
    assert rec["status"] == "HARNESS_ERROR" and calls["repair"] == 0 and calls["submit"] == 0


def test_fix_mode_and_empty_wins_traps(tmp_path):
    cfg = driver.ProblemCfg("p", "c", "cuda", "problems/p/solution/solution.cu", 100)
    st = driver.State(best_total_us=None)
    st.recent = [{"status": "WRONG_ANSWER", "decision": "invalid", "reason": "Max difference 1.6"}]
    assert "修正正确性" in driver.fix_mode_block(cfg, st) and "1.6" in driver.fix_mode_block(cfg, st)
    st.best_total_us, st.recent = 10.0, [{"status": "ACCEPTED", "decision": "keep"}]
    assert driver.fix_mode_block(cfg, st) == ""
    wt = tmp_path / "wins_traps.md"
    wt.write_text("")
    driver.update_wins_traps(wt, "lose", {"conclusion_if_loss": "x"}, None)
    assert "## traps" in wt.read_text() and "- [lose]" in wt.read_text()


def test_bookkeeping_failure_does_not_lose_the_round(tmp_path, monkeypatch):
    cfg, calls = setup(tmp_path, monkeypatch, [{"status": "PASSED"}])
    def boom(*a, **k):
        raise ValueError("bad wins_traps")
    monkeypatch.setattr(driver, "update_wins_traps", boom)
    st = driver.State(best_total_us=100.0)
    rec = driver.one_round(cfg, "fake", st, margin=.01, plateau_n=3, timeout_s=30)
    assert rec["decision"] == "keep" and st.best_total_us == 50.0
    assert any("wins_traps" in e for e in rec["bookkeeping_errors"])
    assert (tmp_path / cfg.solution).read_text().endswith("// faster\n")


def test_latex_spec_extraction():
    from harness.spec_text import convert
    page = ('<main><p>Compute <span class="katex"><span class="katex-mathml"><math><semantics><mrow></mrow>'
            '<annotation encoding="application/x-tex">C = A^n</annotation></semantics></math></span>'
            '<span class="katex-html">C=A n</span></span> now.</p></main>')
    assert "$C = A^n$" in convert(page) and "C=A n" not in convert(page)
