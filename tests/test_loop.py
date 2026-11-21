from harness.loop.driver import ProblemCfg, State, decide, guard_paths, parse_report, render_prompt, update_wins_traps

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
    assert "强制换路线" in p and "2470.0" in p and "CUDA C++" in p


def test_wins_traps_cap(tmp_path):
    f = tmp_path / "wt.md"
    for i in range(20):
        update_wins_traps(f, "keep", {"conclusion_if_win": f"w{i}"}, 100.0 + i)
        update_wins_traps(f, "lose", {"conclusion_if_loss": f"t{i}"}, None)
    t = f.read_text()
    assert t.count("- (") == 16 and t.count("- [lose]") == 16 and "w19" in t and "w3" not in t
