import json

from harness.loop import evaluation, leaderboard


def test_no_bar_by_default(monkeypatch):
    for k in ("HARNESS_SUBMIT_MIN_PCT", "HARNESS_SUBMIT_MIN_US", "HARNESS_SUBMIT_USE_SPREAD", "HARNESS_SUBMIT_MIN_CASE_US"):
        monkeypatch.delenv(k, raising=False)
    assert evaluation.submit_bar_us(86.75, [86.94, 86.75]) == 0
    assert evaluation.case_bar_us(25.36) == 0


def test_per_case_gain_ignores_jitter():
    # 2026-11-26 rms-norm：只改了 #3
    result = {"cases": [{"name": "a", "median_us": 6.40}, {"name": "b", "median_us": 10.72},
                        {"name": "c", "median_us": 44.35}, {"name": "d", "median_us": 24.80}],
              "reference_cases": [{"name": "a", "median_us": 6.42}, {"name": "b", "median_us": 10.70},
                                  {"name": "c", "median_us": 44.30}, {"name": "d", "median_us": 25.36}]}
    assert abs(evaluation.per_case_gain(result) - 0.56) < 1e-6
    result["cases"][3]["median_us"] = 25.30
    assert evaluation.per_case_gain(result) == 0


BOARD = """practice-2026-11-26
A
Base 1000
B
Base 1000
Rank\tCaptain account\t
1\t@top\t1022.0000
18 attempts · 15:43

1230.0000
32 attempts · 16:09

2252.0000\t2026-11-27 02:09:50.634
2\t@me(you)\t982.5644
29 attempts · 18:35

1024.0936
9 attempts · 17:58

2006.6580\t2026-11-27 04:35:53.231
"""


def test_leaderboard_parse(tmp_path, monkeypatch):
    results = tmp_path / "r.jsonl"
    results.write_text("\n".join(json.dumps(x) for x in [
        {"contest": "practice-2026-11-26", "problem": "selu", "points": 982.5644, "total_us": 390.06},
        {"contest": "practice-2026-11-26", "problem": "rms-norm", "points": 1024.0936, "total_us": 81.39}]))
    monkeypatch.setattr(leaderboard, "RESULTS", results)
    data = leaderboard.build(BOARD)
    rms = data["problems"]["rms-norm"]
    assert rms["column"] == "B" and rms["our_rank"] == 2
    assert abs(rms["top_us"] - 81.39 * 1024.0936 / 1230) < 1e-6
    monkeypatch.setattr(leaderboard, "STORE", tmp_path / "latest.json")
    leaderboard.STORE.write_text(json.dumps(data))
    assert 0.16 < leaderboard.gap("rms-norm") < 0.17
    assert "榜首" in leaderboard.prompt_text("rms-norm")
