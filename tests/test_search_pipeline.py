import os
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest


from harness.loop import driver
from harness.loop.workspace import session
from harness.profile.ncu_summary import classify, ncu_command
from harness.platform_exec.parsers import parse_submission_detail
from tests.test_platform_parsers import DETAIL


def test_platform_to_driver_contract():
    assert driver.decide(parse_submission_detail(DETAIL), 600, .08) == "keep"
    for value in (-1, 0, float("nan"), float("inf"), "10"):
        assert driver.decide({"status": "ACCEPTED", "total_us": value}, None, .08) == "invalid"


def accepted(t, submission_id=None):
    return {"status": "ACCEPTED", "total_us": t, "submission_id": submission_id}


def test_platform_confirmation(monkeypatch):
    monkeypatch.setenv("HARNESS_PLATFORM_CONFIRM", "1")  # 复测已改为可选
    st = driver.State(best_total_us=100)
    for repeats, expected in [([accepted(89, "1"), accepted(97, "2")], "tie"),
                              ([accepted(80, "1"), accepted(82, "1")], "invalid"),
                              ([accepted(80, "1"), accepted(84, "2")], "keep")]:
        with patch.object(driver, "platform_eval", side_effect=repeats):
            res = driver.evaluate(None, Path("candidate"), "platform", st, .08)
        assert driver.decide(res, 100, .08) == expected


def test_hybrid_screen_uses_local_parent_only():
    st = driver.State(best_total_us=100, best_local_us=40)
    with patch.object(driver, "local_eval", return_value=accepted(42)), patch.object(driver, "platform_eval") as plat:
        res = driver.evaluate(None, Path("kernel"), "local+platform", st, .08)
    assert res["screen_decision"] == "lose"
    plat.assert_not_called()


def test_session_discards_out_of_scope_and_failed_edits(tmp_path):
    (tmp_path / "judge").write_text("original")
    for command, expected in [
        ("open('judge','w').write('changed')", 126),
        ("open('result','w').write('partial'); raise SystemExit(7)", 7),
        ("from pathlib import Path; Path('result').symlink_to('judge')", 126),
        ("open('result','w').write('ok')", 0),
    ]:
        assert session(tmp_path, ["judge"], {"result"}, [sys.executable, "-c", command], 5,
                       tmp_path / "cli.log") == expected
        assert (tmp_path / "judge").read_text() == "original"
        assert (tmp_path / "result").exists() == (expected == 0)


def test_profile_range_and_missing_sol():
    cmd = ncu_command(["python", "worker"], nvtx_range="harness_solution")
    assert "harness_solution/" in cmd and not any("launch-count" in opt for opt in cmd)
    assert classify({}) == "unknown"


@pytest.mark.parametrize("lang,suffix,comment", [("cuda", ".cu", "//"), ("cute", ".py", "#")])
def test_loop_cli_accept_reject_resume(tmp_path, lang, suffix, comment):
    # Real driver, subprocess agent, lint, Git promotion and JSONL. Only GPU workers are fixtures.
    root = Path(__file__).resolve().parents[1]
    for directory in ("harness", "autosubmit", "problems/gemm-relu"):
        shutil.copytree(root / directory, tmp_path / directory, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("AGENTS.md", ".gitignore"):
        shutil.copy(root / name, tmp_path / name)
    sol = Path("problems/gemm-relu/solution/solution").with_suffix(suffix)
    pd = sol.parents[1]
    (tmp_path / "harness/local/__main__.py").write_text("""
import json, sys
from pathlib import Path
s = Path(sys.argv[sys.argv.index('--file') + 1]).read_text()
t = 110 if 'test-slower' in s else 80 if 'test-faster' in s else 100
print(json.dumps({'status':'Accepted', 'total_us':t, 'cases':[{'name':'a','median_us':t}]}))
""")
    (tmp_path / "harness/profile/__main__.py").write_text("print('fixture profile')")
    agent = tmp_path / "fake_agent.py"
    agent.write_text(f"""
from pathlib import Path
p = Path({str(sol)!r})
s = p.read_text()
p.write_text(s + ('{comment} test-slower' if 'test-faster' in s else '{comment} test-faster') + '\\n')
Path({str(pd / 'round_report.md')!r}).write_text('hypothesis: tile\\nfrom_insight: H0\\npredicted_total_us: 80')
""")
    (tmp_path / "harness/loop/agents.toml").write_text("[fake]\ncmd = " + json.dumps([sys.executable, str(agent)]))
    def run(*cmd):
        return subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True, text=True)
    run("git", "init", "-q")
    run("git", "config", "user.name", "Test")
    run("git", "config", "user.email", "test@localhost")
    run("git", "add", ".")
    run("git", "commit", "-qm", "seed")
    for _ in range(2):
        run(sys.executable, "-m", "harness.loop", "--problem", "gemm-relu", "--agent", "fake",
            "--eval", "local", "--lang", lang, "--rounds", "1")
    rows = [json.loads(x) for x in (tmp_path / "archive/rounds.jsonl").read_text().splitlines()]
    assert [r["decision"] for r in rows] == ["keep", "keep", "keep", "lose"]
    assert all(row["lang"] == lang for row in rows)
    assert rows[1]["samples_us"] == [80, 100, 100, 80]
    assert rows[1]["parent_sha"] == rows[0]["candidate_sha"]
    assert rows[3]["parent_sha"] == rows[1]["candidate_sha"]
    assert "test-slower" not in (tmp_path / sol).read_text()
    assert "fixture profile" in (tmp_path / pd / "scratch/profile_best.txt").read_text()


def test_profile_cli_queries_then_collects_only_supported_metrics(tmp_path, monkeypatch):
    from harness.profile.ncu_summary import profile
    from tests.test_ncu import CSV
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    profiler = tmp_path / "ncu"
    profiler.write_text(
        "#!" + sys.executable + "\nimport sys\n"
        "if '--query-metrics-mode' in sys.argv:\n"
        "    print('gpu__time_duration.sum sm__throughput.avg.pct_of_peak_sustained_elapsed')\n"
        "else:\n"
        "    assert '--nvtx-include' in sys.argv and 'harness_solution/' in sys.argv\n"
        "    assert not any('sm__inst_executed_pipe_fp32' in a for a in sys.argv)\n"
        f"    print({CSV!r})\n"
    )
    profiler.chmod(0o755)
    summary, kernels = profile(["python", "worker"], nvtx_range="harness_solution")
    assert "不可用指标" in summary and kernels[0]["launches"] == 2


def test_loop_forks_losing_case_winner_and_compares_to_incumbent(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for directory in ("harness", "autosubmit", "problems/gemm-relu"):
        shutil.copytree(root / directory, tmp_path / directory, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(root / ".gitignore", tmp_path)
    (tmp_path / "harness/local/__main__.py").write_text("""
import json, sys
from pathlib import Path
src = Path(sys.argv[sys.argv.index('--file')+1]).read_text()
times = [30, 40] if '// merged' in src else [20, 100] if '// variant' in src else [50, 50]
print(json.dumps({'status':'Accepted', 'total_us':sum(times), 'cases':[
    {'name':str(i), 'median_us':t, 'samples_us':[t,t]} for i,t in enumerate(times)]}))
""")
    (tmp_path / "harness/profile/__main__.py").write_text("""
import json, sys
idx = int(sys.argv[sys.argv.index('--case-index') + 1])
print(json.dumps({'status':'collected', 'launches':[
    {'launch_id':str(i), 'kernel':'same', 'metrics':{'gpu__time_duration.sum':i+1},
     'class':'unknown', 'hypotheses':[]} for i in (0,1)], 'index_seen':idx}))
""")
    agent = tmp_path / "agent.py"
    agent.write_text("""
from pathlib import Path
p = Path('problems/gemm-relu/solution/solution.cu')
text = p.read_text()
p.write_text(text + ('// merged' if '// variant' in text else '// variant') + '\\n')
p.parents[1].joinpath('round_report.md').write_text('hypothesis: branch\\nfrom_insight: H0\\npredicted_total_us: 70')
""")
    (tmp_path / "harness/loop/agents.toml").write_text("[fake]\ncmd = " + json.dumps([sys.executable, str(agent)]))
    def run(*cmd):
        subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True, text=True)
    run("git", "init", "-q")
    run("git", "config", "user.name", "Test")
    run("git", "config", "user.email", "test@localhost")
    run("git", "add", ".")
    run("git", "commit", "-qm", "seed")
    run(sys.executable, "-m", "harness.loop", "--problem", "gemm-relu", "--agent", "fake",
        "--eval", "local", "--rounds", "2", "--branch-every", "1")
    baseline, loser, winner = map(json.loads, (tmp_path / "archive/rounds.jsonl").read_text().splitlines())
    assert (loser["decision"], winner["decision"]) == ("lose", "keep")
    assert winner["parent_sha"] == loser["candidate_sha"]
    assert winner["incumbent_sha"] == baseline["candidate_sha"]
    assert winner["samples_us"] == [70, 100, 100, 70]
    data = json.loads((tmp_path / winner["evidence"]).read_text())
    assert [o["role"] for o in data["observations"]] == ["candidate", "incumbent", "incumbent", "candidate"]
    assert data["observations"][0]["result"]["cases"][0]["samples_us"] == [30, 30]
    assert "samples_us" not in winner["cases"][0]
    loser_data = json.loads((tmp_path / loser["evidence"]).read_text())["feedback"]
    assert loser_data["profile"]["source_sha"] == loser["candidate_sha"]
    assert loser_data["profile"]["index_seen"] == loser_data["profile"]["case_index"] == 1
    assert [row["launch_id"] for row in loser_data["profile"]["launches"]] == ["0", "1"]
    assert "launch 1 same" in loser["feedback"]
    assert "launch 1 same" in driver.make_digest([loser])
    assert data["feedback"]["schedule"]["plan"]["algorithm"]["family"] == "fused-gemm-bias-relu"
