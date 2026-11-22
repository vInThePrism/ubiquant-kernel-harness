from harness.loop.driver import (ProblemCfg, State, decide, guard_paths, parse_report, render_prompt,
                                 render_reflect_prompt, update_wins_traps)
from harness.loop.digest import digest

CFG = ProblemCfg(slug="gemm-relu", contest="practice-x", lang="cuda",
                 solution="problems/gemm-relu/solution/solution.cu", base=1000, t_std_ms=1.75299)


def test_decide():
    assert decide({"status": "Wrong Answer"}, 100, 0.03) == "invalid"
    assert decide({"status": "Accepted", "total_us": 90}, 100, 0.03) == "keep"
    assert decide({"status": "Accepted", "total_us": 99}, 100, 0.03) == "tie"
    assert decide({"status": "Accepted", "total_us": 120}, 100, 0.03) == "lose"
    assert decide({"status": "Accepted", "total_us": 120}, None, 0.03) == "keep"


def test_guard():
    ok = [CFG.solution, "problems/gemm-relu/notes.md", "problems/gemm-relu/scratch/a.cu"]
    assert guard_paths(ok, CFG) == []
    assert guard_paths(ok + ["harness/lint/rules.py"], CFG) == ["harness/lint/rules.py"]


def test_parse_report():
    r = parse_report("hypothesis: use 128x128 tiles\nchange_class: tiling\nnoise\n")
    assert r == {"hypothesis": "use 128x128 tiles", "change_class": "tiling"}


def test_render_prompt_plateau():
    st = State(best_total_us=2470.0, best_points=709.0, no_gain_rounds=5)
    p = render_prompt(CFG, st, plateau_n=4)
    assert "停滞诊断" in p and "2470.0" in p and "CUDA C++" in p


def test_wins_traps_cap(tmp_path):
    f = tmp_path / "wt.md"
    for i in range(20):
        update_wins_traps(f, "keep", {"conclusion_if_win": f"w{i}"}, 100.0 + i)
        update_wins_traps(f, "lose", {"conclusion_if_loss": f"t{i}"}, None)
    t = f.read_text()
    assert t.count("- (") == 16 and t.count("- [lose]") == 16 and "w19" in t and "w3" not in t


def test_reflect_guard_only_insights():
    ins = "problems/gemm-relu/insights.md"
    assert guard_paths([ins], CFG, allowed={ins}) == []
    assert guard_paths([ins, CFG.solution], CFG, allowed={ins}) == [CFG.solution]


def test_parse_report_prediction():
    r = parse_report("from_insight: H2\npredicted_total_us: 1900\n")
    assert r == {"from_insight": "H2", "predicted_total_us": "1900"}


def test_digest():
    rounds = [
        {"decision": "keep", "total_us": 3000.0, "change_class": "tiling", "hypothesis": "seed",
         "cases": [{"name": "a", "median_us": 1000.0}, {"name": "b", "median_us": 2000.0}]},
        {"decision": "lose", "total_us": 3300.0, "change_class": "pipeline", "predicted_total_us": "2700",
         "cases": [{"name": "a", "median_us": 900.0}, {"name": "b", "median_us": 2400.0}]},
        {"decision": "invalid", "reason": "lint", "change_class": "tensor-core"},
        {"decision": "keep", "total_us": 2400.0, "change_class": "tensor-core", "hypothesis": "wgmma"},
    ]
    d = digest(rounds)
    assert "当前最优 2400.0" in d and "pipeline: 试 1 次" in d and "a:-10%" in d and "b:+20%" in d
    assert "lint×1" in d and "预测偏差" in d and len(d.splitlines()) < 30


def test_prompts_render():
    st = State(best_total_us=2470.0, best_points=709.0, no_gain_rounds=0)
    p = render_prompt(CFG, st, 4, "DIGEST", "PROFILE")
    assert "DIGEST" in p and "PROFILE" in p and "predicted_total_us" in p and "insights.md" in p
    r = render_reflect_prompt(CFG, 8, "DIGEST", "PROFILE")
    assert "DIGEST" in r and "第 8 轮后" in r and "H1:" in r


def test_case_champions():
    from harness.loop.digest import case_champions, champions_text
    best = {"decision": "keep", "status": "Accepted", "backend": "local", "ts": "1", "total_us": 300.0,
            "cases": [{"name": "small", "median_us": 100.0}, {"name": "big", "median_us": 200.0}]}
    loser = {"decision": "lose", "status": "Accepted", "backend": "local", "ts": "2", "total_us": 330.0,
             "change_class": "tiling", "hypothesis": "64x64 tiles",
             "cases": [{"name": "small", "median_us": 70.0}, {"name": "big", "median_us": 260.0}]}
    other_backend = {"decision": "lose", "status": "Accepted", "backend": "platform", "ts": "3",
                     "cases": [{"name": "small", "median_us": 10.0}]}
    wrong = {"decision": "invalid", "status": "Wrong Answer", "backend": "local", "ts": "4",
             "cases": [{"name": "big", "median_us": 1.0}]}
    ch = case_champions([best, loser, other_backend, wrong])
    assert [(c["case"], c["ts"]) for c in ch] == [("small", "2")] and round(ch[0]["gain_pct"]) == 30
    t = champions_text(ch, ".cu", "gemm-relu")
    assert "archive/candidates/gemm-relu/2.cu" in t and "small" in t
    assert "暂无" in champions_text([], ".cu", "x")
