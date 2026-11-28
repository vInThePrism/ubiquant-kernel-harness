import json
from pathlib import Path

import pytest

from harness.experience.lessons import find, lessons_text, recall, route
from harness.loop.evaluation import review_gate
from harness.review import paired
from harness.review.measure import measure


def _tsv(rows):
    return ("group\tcondition\tcase\tround\tcandidate\tus\n"
            + "".join(f"{g}\t{c}\t{i}\t{k}\t{n}\t{v}\n" for g, c, i, k, n, v in rows)).encode()


def _build(saved_by_condition, groups=3, cases=2, base=(10.0, 20.0)):
    """saved_by_condition: {cond: [per-group saving of case 0]}；case 1 不变。"""
    rows, log = [], []
    for cond, savings in saved_by_condition.items():
        for g in range(1, groups + 1):
            for i in range(cases):
                for k in range(3):
                    rows.append((g, cond, i, k, "baseline", base[i]))
                    gain = savings[g - 1] if i == 0 else 0.0
                    rows.append((g, cond, i, k, "contender", base[i] - gain))
                log.append(f"PASS confirm {cond} group={g} case={i + 1} candidates=2 samples=3")
    return _tsv(rows), "\n".join(log) + "\n"


def test_spread_stats_reports_mad_and_range():
    s = paired.spread_stats([1.0, 2.0, 3.0, -1.0, 2.0])
    assert s["wins"] == 4 and s["rounds"] == 5
    assert s["median_saved_us"] == 2.0
    assert (s["min_saved_us"], s["max_saved_us"]) == (-1.0, 3.0)
    assert s["mad_us"] == 1.0   # |x-2| = 1,0,1,3,0 -> median 1


def test_confirm_keeps_when_every_condition_wins():
    raw, log = _build({"cold": [1.0, 1.2, 0.9], "fixed": [0.5, 0.4, 0.6]})
    r = paired.confirm(raw, log, cases=2, groups=3, conditions=["cold", "fixed"])
    assert r["decision"] == "keep_for_official" and r["checks_passed"]
    assert r["conditions"]["cold"]["wins"] == 3
    assert r["conditions"]["cold"]["per_case_saved_us"] == [pytest.approx(1.0), 0.0]
    assert r["conditions"]["cold"]["largest_case_regression"] is None


def test_confirm_flags_condition_split_and_retests():
    raw, log = _build({"cold": [1.0, 1.0, 1.0], "fixed": [-0.5, -0.5, -0.5]})
    r = paired.confirm(raw, log, cases=2, groups=3, conditions=["cold", "fixed"])
    assert r["decision"] == "retest"
    assert paired.condition_split(r)
    assert r["conditions"]["fixed"]["largest_case_regression"] == {"case": 0, "slower_us": pytest.approx(0.5)}


def test_confirm_discards_on_failure_and_when_nothing_wins():
    raw, log = _build({"cold": [-1.0, -1.0, -1.0]}, groups=3)
    assert paired.confirm(raw, log, cases=2, groups=3, conditions=["cold"])["decision"] == "discard"
    raw, log = _build({"cold": [1.0, 1.0, 1.0]})
    failed = paired.confirm(raw, log + "FAIL cold group=1 case=1\n", cases=2, groups=3, conditions=["cold"])
    assert failed["decision"] == "discard"


def test_confirm_needs_full_pass_log_and_two_groups():
    raw, log = _build({"cold": [1.0, 1.0, 1.0]})
    short = "\n".join(log.splitlines()[:-1])
    assert paired.confirm(raw, short, cases=2, groups=3, conditions=["cold"])["decision"] == "retest"
    raw, log = _build({"cold": [1.0]}, groups=1)
    assert paired.confirm(raw, log, cases=2, groups=1, conditions=["cold"])["decision"] == "retest"


def test_confirm_rejects_missing_cells():
    raw, log = _build({"cold": [1.0, 1.0, 1.0]})
    with pytest.raises(paired.ReviewError):
        paired.confirm(raw, log, cases=3, groups=3, conditions=["cold"])


def test_source_hash_binding():
    a, b = "a" * 64, "b" * 64
    log = f"BASELINE_SHA256 {a}\nCANDIDATE_SHA256 {b}\n"
    assert paired.verify_source_hashes(log, a, b)["candidate_sha256"] == b
    with pytest.raises(paired.ReviewError):
        paired.verify_source_hashes(log, a, a)
    with pytest.raises(paired.ReviewError):
        paired.verify_source_hashes("", a, b)


def test_screen_ranks_variants_per_case():
    rows = []
    for g in (1, 2):
        for k in range(3):
            rows += [(g, "cold", 0, k, "baseline", 10.0), (g, "cold", 0, k, "v1", 9.0), (g, "cold", 0, k, "v2", 9.5)]
    out = paired.screen(_tsv(rows), limit=2)
    assert [o["candidate"] for o in out["per_case"][0]] == ["v1", "v2"]


def test_summarize_pairs_matches_baaB_layout():
    s = paired.summarize_pairs([100.0, 101.0], [98.0, 99.5])
    assert s["wins"] == 2 and s["median_saved_us"] == pytest.approx(1.75)


def test_measure_alternates_order_and_writes_confirm_inputs(tmp_path: Path):
    base, cand = tmp_path / "b.cu", tmp_path / "c.cu"
    base.write_text("base"), cand.write_text("cand")
    seen = []

    def runner(problem, file, cache, iters):
        seen.append((file.name, cache))
        t = 10.0 if file.name == "b.cu" else 9.0
        return {"status": "Accepted", "cases": [{"name": "c0", "median_us": t, "samples_us": [t, t, t]},
                                                {"name": "c1", "median_us": t, "samples_us": [t, t, t]}]}

    info = measure("p", base, cand, conditions=["cold", "fixed"], groups=2, iters=3, out_dir=tmp_path / "o", runner=runner)
    assert info["all_passed"] and info["cases"] == 2
    # 第 1 批先基线、第 2 批先候选
    assert [f for f, _ in seen[:2]] == ["b.cu", "c.cu"] and [f for f, _ in seen[4:6]] == ["c.cu", "b.cu"]
    assert {c for _, c in seen} == {"cold", "warm"}
    log = Path(info["log"]).read_text()
    r = paired.confirm(Path(info["timings"]).read_bytes(), log, cases=2, groups=2, conditions=["cold", "fixed"])
    assert r["decision"] == "keep_for_official"
    paired.verify_source_hashes(log, paired.sha256_file(base), paired.sha256_file(cand))


def test_measure_failure_is_logged_and_discards(tmp_path: Path):
    base, cand = tmp_path / "b.cu", tmp_path / "c.cu"
    base.write_text("x"), cand.write_text("y")

    def runner(problem, file, cache, iters):
        if file.name == "c.cu":
            return {"status": "Wrong Answer"}
        return {"status": "Accepted", "cases": [{"name": "c0", "median_us": 1.0}]}

    info = measure("p", base, cand, conditions=["cold"], groups=2, iters=3, out_dir=tmp_path / "o", runner=runner)
    assert not info["all_passed"] and "FAIL" in Path(info["log"]).read_text()


def test_lessons_same_name_first_then_family():
    assert find("kl-loss") and "同名题" in lessons_text("kl-loss")
    assert lessons_text("no-such-problem") == ""
    assert len(lessons_text("kl-loss")) <= 1400
    rows = recall("rms-norm", families=["reduction", "normalization"])
    assert rows and all(not r["same_problem"] for r in rows)
    assert all({"reduction", "normalization"} & set(r["overlap"]) for r in rows)
    json.loads((Path(__file__).resolve().parents[1] / "docs/knowledge/iquest/ranked_lessons.json").read_text())


def test_lessons_pick_the_ranked_submission():
    # kl-loss 有 4 份 lesson.json，只应取榜单记录的那一份
    from harness.experience.lessons import _lesson, _ranked
    item = _ranked()["practice-2026-11-23-kl-loss"]
    assert _lesson("practice-2026-11-23-kl-loss", item["submission_id"])["source_submission"] == item["submission_id"]


def test_route_by_semantic_signals():
    r = route("x", text="Compute the softmax: for each row take the row-wise max and sum of exponentials.")
    assert r["primary_family"] in r["families"] and r["search_space"][0]["risk"]
    assert route("x", text="")["primary_family"] == "unknown"


def test_review_gate_policy(monkeypatch):
    assert review_gate(lambda: {"decision": "keep_for_official"})[0] == "keep"
    assert review_gate(lambda: {"decision": "discard"})[0] == "lose"
    assert review_gate(lambda: {"decision": "retest"})[0] == "keep"
    assert review_gate(lambda: {"decision": "retest"}, "hold")[0] == "lose"


def test_run_evaluation_blocks_submission_on_failed_review(tmp_path):
    import threading
    from types import SimpleNamespace
    from harness.loop.evaluation import run_evaluation
    st = SimpleNamespace(best_total_us=100.0, best_local_us=100.0, champion_samples=[])
    fast = {"status": "Accepted", "total_us": 90.0, "cases": [{"name": "a", "median_us": 90.0}],
            "reference_total_us": 100.0}
    calls = []

    def measure(backend, file, role):
        calls.append(backend)
        return {"status": "Accepted", "total_us": 89.0} if backend == "platform" else dict(fast)

    lock = threading.Lock()
    blocked = run_evaluation(tmp_path / "c.cu", tmp_path / "b.cu", "local+platform", st, 0.0, measure, lock,
                             review=lambda: {"decision": "discard"})
    assert blocked["screen_decision"] == "lose" and "platform" not in calls
    passed = run_evaluation(tmp_path / "c.cu", tmp_path / "b.cu", "local+platform", st, 0.0, measure, lock,
                            review=lambda: {"decision": "keep_for_official"})
    assert passed["backend"] == "platform" and passed["review_confirm"]["decision"] == "keep_for_official"


def test_iteration_guide_and_role_contracts(monkeypatch):
    from harness.loop import driver
    guide = driver.iteration_guide()
    assert "选方向" in guide and "../../" not in guide
    monkeypatch.setenv("HARNESS_ITERATION_GUIDE", "0")
    assert driver.iteration_guide() == ""
    assert {"correctness_risk", "target_inputs"} <= driver.REPORT_KEYS
    round_tpl = (Path(driver.REPO) / "harness/loop/round_prompt.md").read_text()
    reflect_tpl = (Path(driver.REPO) / "harness/loop/reflect_prompt.md").read_text()
    assert "correctness_risk:" in round_tpl and "target_inputs:" in round_tpl
    assert "若被推翻" in reflect_tpl and "父版本" in reflect_tpl


def test_lint_warns_on_measurement_calls():
    from harness.lint.rules import lint
    src = 'extern "C" void solution(float* x, int n) { float ms; cudaEventElapsedTime(&ms, a, b); }'
    found = [v for v in lint(src, "cuda")["violations"] if v["rule"].startswith("anti-gaming")]
    assert found and found[0]["severity"] == "warning"
