import json

from autosubmit import orchestrator as auto
from harness.loop.workspace import scratch_path
from autosubmit.platform import same_source


def test_parse_url_contest_and_problem():
    assert auto.parse_url("https://x/contests/practice-2026-11-25/problems/matrix-power") == ("practice-2026-11-25", "matrix-power")
    assert auto.parse_url("https://x/contests/practice-2026-11-25") == ("practice-2026-11-25", None)


def test_same_source_ignores_whitespace_and_line_numbers():
    code = "extern \"C\" void solution(float* a) {\n  a[0] = 1;\n}\n" * 40
    assert same_source("  " + code.replace("\n", "\n\n"), code)
    assert not same_source("something else entirely", code)


def test_scratch_outputs_are_ignored():
    assert scratch_path("problems/x/scratch/a.cu") and scratch_path(".codex/x") and not scratch_path("problems/x/notes.md")


def test_budget_and_best_from_platform_log(tmp_path, monkeypatch):
    log = tmp_path / "r.jsonl"
    rows = [{"cmd": "submit", "contest": "c", "problem": "a", "status": "ACCEPTED", "total_us": 10.0, "points": 900},
            {"cmd": "submit", "contest": "c", "problem": "a", "status": "ACCEPTED", "total_us": 8.0, "points": 1100},
            {"cmd": "run", "contest": "c", "problem": "a", "status": "PASSED"},
            {"cmd": "submit", "contest": "other", "problem": "a", "status": "ACCEPTED", "total_us": 1.0}]
    log.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(auto, "RESULTS", log)
    assert auto.used("c") == 2 and auto.used("c", "b") == 0
    assert auto.best("c", "a")["total_us"] == 8.0
    r = auto.Runner("c", ["a", "b"], 5, ["codex"], 1, 2, "cuda")
    assert r.available() == 3
