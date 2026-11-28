"""ForgeKernel 风格的题目合同、计分口径可比性、提交门与晋级规则。"""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness import contract as C
from harness.loop import driver

SIG = 'extern "C" void solution(const float* x, float* y, size_t n)'


def make_problem(repo: Path, slug="p", t_std=0.5, statement=True, starter=True):
    pd = repo / "problems" / slug
    (pd / "spec").mkdir(parents=True, exist_ok=True)
    (pd / "problem.toml").write_text(f'contest = "practice-x"\nlang = "cuda"\n'
                                     f'solution = "problems/{slug}/solution/solution.cu"\nbase = 1000.0\n'
                                     f't_std_ms = {t_std}\n')
    if statement:
        (pd / "spec" / "problem.md").write_text("Compute y = relu(x) for a vector of n floats on an H20.\n"
                                                "Points = base × min(1.5, T_std / total GPU time).\n"
                                                "Thrust is not allowed.\n")
    if starter:
        (pd / "spec" / "starter.cu").write_text(f"#include <cuda_runtime.h>\n{SIG} {{\n}}\n")
    return pd


def test_sync_derives_fields_and_is_immutable(tmp_path):
    make_problem(tmp_path)
    p = C.sync("p", tmp_path)
    assert p["contract_version"] == 1 and not C.missing_for_submission(p)
    assert C.verified(p, "signature") == " ".join(SIG.split())
    assert C.verified(p, "ranking_metric") == "official_score" and C.verified(p, "prohibited_symbols") == ["thrust"]
    assert p["scoring_key"][:2] == ["practice-x", "base=1000.0;T_std_ms=0.5"]
    assert C.sync("p", tmp_path)["contract_version"] == 1            # 没变化不新建版本
    profile = tmp_path / "archive/contracts/p/v1/profile.json"
    profile.write_text(profile.read_text().replace("practice-x", "tampered"))
    with pytest.raises(C.ContractError):
        C.load("p", 1, tmp_path)


def test_unknown_without_evidence_blocks_submission(tmp_path):
    make_problem(tmp_path, statement=False, starter=False)
    p = C.sync("p", tmp_path)
    assert set(C.missing_for_submission(p)) == set(C.SUBMISSION_FIELDS)
    assert C.verified(p, "semantics") is None


def test_t_std_change_creates_new_incomparable_version(tmp_path):
    make_problem(tmp_path, t_std=0.5)
    v1 = C.sync("p", tmp_path)
    old_row = {"ts": time.time() - 10, "total_us": 100.0}
    assert C.row_comparable("p", old_row, v1, tmp_path)
    time.sleep(0.01)
    make_problem(tmp_path, t_std=0.4)
    v2 = C.sync("p", tmp_path)
    assert v2["contract_version"] == 2 and v2["scoring_key"] != v1["scoring_key"]
    assert not C.row_comparable("p", old_row, v2, tmp_path)
    assert C.row_comparable("p", {"ts": time.time() + 1}, v2, tmp_path)
    assert C.row_comparable("p", {"scoring_key": v2["scoring_key"]}, v2, tmp_path)


def test_contradicting_evidence_and_manual_update(tmp_path):
    make_problem(tmp_path)
    C.sync("p", tmp_path)
    p = C.update("p", {"signature": 'extern "C" void solution(double* x)'}, "wrong note", repo=tmp_path)
    assert p["fields"]["signature"]["status"] == "contradicted"
    assert "signature (contradicted)" in C.missing_for_submission(p)
    p = C.update("p", {"numerical_tolerance": {"atol": 1e-5}}, "statement section 3", repo=tmp_path)
    assert p["contract_version"] == 3
    with pytest.raises(C.ContractError):
        C.update("p", {"not_a_field": 1}, "x", repo=tmp_path)


def test_accepted_source_with_renamed_params_is_not_a_contradiction(tmp_path):
    pd = make_problem(tmp_path)
    src = pd / "scratch" / "platform_best.cu"
    src.parent.mkdir()
    src.write_text('extern "C" void solution(const float* in, float* out, size_t count) {}\n')
    import hashlib
    (pd / "official_baseline.json").write_text(json.dumps({
        "status": "ACCEPTED", "file": str(src.relative_to(tmp_path)),
        "source_sha": hashlib.sha256(src.read_bytes()).hexdigest()}))
    assert C.sync("p", tmp_path)["fields"]["signature"]["status"] == "verified"


def test_signature_check_allows_renamed_params_only(tmp_path):
    make_problem(tmp_path)
    p = C.sync("p", tmp_path)
    assert C.signature_check(p, 'extern "C" void solution(const float* a, float* b, size_t m) {}') is None
    assert C.signature_check(p, 'extern "C" void solution(float* a, float* b, size_t m) {}')
    assert C.signature_check(p, 'extern "C" void solution(const float* a, float* b, int m) {}')


def test_compare_outcomes():
    prof = {"fields": {"ranking_metric": {"status": "verified", "value": "official_score"},
                       "baseline": {"status": "verified", "value": {"base": 1000.0}}}, "scoring_key": ["x"]}
    s = lambda us, pts: {"total_us": us, "points": pts}
    assert C.compare([s(100, 1000)], [s(90, 1111)], prof)["outcome"] == "BETTER"
    assert C.compare([s(100, 1000)], [s(99.5, 1005)], prof)["outcome"] == "UNCERTAIN"
    assert C.compare([s(100, 1000)], [s(101, 990)], prof)["outcome"] == "NO_CONFIRMED_GAIN"
    capped = C.compare([s(50, 1500)], [s(40, 1500)], prof)
    assert capped["outcome"] == "BETTER" and capped["capped_tiebreak"]
    assert C.compare([s(100, 1000), s(98, 1020), s(102, 980)], [s(99, 1010)], prof)["before"] == 1000
    assert C.compare([], [s(1, 1)], prof)["outcome"] == "INCOMPARABLE"
    assert C.compare([s(1, 1)], [s(1, 1)], prof, same_source=True)["outcome"] == "NO_CONFIRMED_GAIN"
    assert C.compare([s(100, None)], [s(90, None)], {"fields": {}, "scoring_key": ["x"]})["metric_source"] == "fallback_runtime"


def _promotion_env(tmp_path, monkeypatch):
    make_problem(tmp_path)
    monkeypatch.setattr(driver, "REPO", tmp_path)
    cfg = driver.ProblemCfg("p", "practice-x", "cuda", "problems/p/solution/solution.cu", 1000.0)
    inc, cand = tmp_path / "inc.cu", tmp_path / "cand.cu"
    inc.write_text("a"), cand.write_text("b")
    st = driver.State(best_total_us=100.0, best_points=1000.0, submissions_left=5)
    return cfg, st, inc, cand


def test_promotion_repeats_uncertain_then_holds(tmp_path, monkeypatch):
    cfg, st, inc, cand = _promotion_env(tmp_path, monkeypatch)
    first = {"status": "ACCEPTED", "total_us": 99.6, "points": 1004.0, "submission_id": "s1"}
    again = {"status": "ACCEPTED", "total_us": 100.2, "points": 998.0, "submission_id": "s2"}
    calls = []
    res = driver.forgekernel_promotion(cfg, st, inc, cand, dict(first), lambda: calls.append(1) or again)
    assert calls == [1] and res["official_comparison"]["repeated"]
    assert res["submission_ids"] == ["s1", "s2"] and res["promotion_decision"] == "tie"


def test_promotion_keeps_better_without_repeat_and_obeys_switch(tmp_path, monkeypatch):
    cfg, st, inc, cand = _promotion_env(tmp_path, monkeypatch)
    res = driver.forgekernel_promotion(cfg, st, inc, cand,
                                       {"status": "ACCEPTED", "total_us": 80.0, "points": 1250.0, "submission_id": "s"},
                                       lambda: pytest.fail("no repeat for BETTER"))
    assert res["promotion_decision"] == "keep"
    monkeypatch.setenv("HARNESS_UNCERTAIN_REPEAT", "0")
    res = driver.forgekernel_promotion(cfg, st, inc, cand,
                                       {"status": "ACCEPTED", "total_us": 99.8, "points": 1002.0, "submission_id": "s"},
                                       lambda: pytest.fail("repeat disabled"))
    assert res["promotion_decision"] == "tie"


def test_submission_gate_blocks_unverified_contract(tmp_path, monkeypatch):
    make_problem(tmp_path, statement=False, starter=False)
    monkeypatch.setattr(driver, "REPO", tmp_path)
    cfg = driver.ProblemCfg("p", "practice-x", "cuda", "problems/p/solution/solution.cu", 1000.0)
    sol = tmp_path / cfg.solution
    sol.parent.mkdir(parents=True)
    sol.write_text("x")
    cand = tmp_path / "cand.cu"
    cand.write_text('extern "C" void solution() {}')
    st = driver.State(best_total_us=100.0)
    monkeypatch.setattr(driver, "platform_eval", lambda *a, **k: pytest.fail("must not submit"))
    res = driver.evaluate(cfg, cand, "platform", st, 0.0)
    assert res["status"] == "Contract Unresolved" and driver.decide(res, 100.0, 0) == "invalid"


def test_contract_cli(tmp_path):
    import subprocess, sys
    out = subprocess.run([sys.executable, "-m", "harness.contract", "--help"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert "sync" in out.stdout and out.returncode == 0


def test_cached_result_from_old_scoring_is_rebaselined(tmp_path, monkeypatch):
    make_problem(tmp_path, t_std=0.5)
    C.sync("p", tmp_path)
    time.sleep(0.01)
    make_problem(tmp_path, t_std=0.4)
    C.sync("p", tmp_path)                      # v2：T_std 变了
    monkeypatch.setattr(driver, "REPO", tmp_path)
    cfg = driver.ProblemCfg("p", "practice-x", "cuda", "problems/p/solution/solution.cu", 1000.0)
    src = tmp_path / "s.cu"
    src.write_text("x")
    old = {"status": "ACCEPTED", "total_us": 50.0, "cached": True, "submission_id": "old", "ts": time.time() - 60}
    fresh = {"status": "ACCEPTED", "total_us": 51.0, "submission_id": "new", "ts": time.time()}
    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        return SimpleNamespace(stdout=json.dumps(fresh if "--repeat" in cmd else old), returncode=0)

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    res = driver.platform_eval(cfg, src)
    assert res["submission_id"] == "new" and res["rebaselined_from"] == "old"
    assert "--repeat" in seen[-1] and "--repeat" not in seen[0]
