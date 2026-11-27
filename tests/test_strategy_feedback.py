"""实测下限、逐用例对比、无效改动结论、预测偏差、移植轮。"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness.loop import driver
from harness.loop.driver import (State, add_trap, case_deltas, deltas_text, headroom_lines, headroom_rows,
                                 near_limit, prediction_bias_text)

CASES = [
    {"name": "big", "median_us": 304.0, "copy_us": 292.0, "min_bytes": 1_073_741_824,
     "args": ["in(64, 128, 128, 128) float32", "2", "out(64, 128, 128, 128) float32"]},
    {"name": "mid", "median_us": 31.0, "copy_us": 18.0, "min_bytes": 67_108_864, "args": ["in(8, 1024, 1024) float32"]},
]


@pytest.fixture(autouse=True)
def fixed_limits(monkeypatch):
    """下限依赖全局实测数据；测试里固定成 3.6 TB/s、最小 kernel 2.8 μs。"""
    import time as _t
    from harness.loop import driver as _d
    monkeypatch.setattr(_d, "_LIMITS_CACHE", {"at": _t.time() + 1e9, "value": (3.6e6, 2.8)})


def test_measured_floor_ranks_and_flags_near_limit(monkeypatch):
    monkeypatch.delenv("HARNESS_NEAR_LIMIT", raising=False)
    lines = headroom_lines(SimpleNamespace(), CASES, [{"name": "big", "runtime_us": 304.8}])
    assert lines[0].startswith("- #1 mid") and "最高有效带宽 3.60 TB/s" in lines[0] and "还能省 12.36" in lines[0]
    assert "优先级低" in lines[1] and "官方 304.80" in lines[1]
    assert "平均每 SM" in lines[1] and "in(64, 128, 128, 128) float32" in lines[1]


def test_near_limit_stops_only_when_little_is_left(monkeypatch):
    monkeypatch.setenv("HARNESS_SUBMIT_MIN_PCT", "0.3")
    monkeypatch.setenv("HARNESS_SUBMIT_MIN_US", "0.5")
    st = State(best_local_cases=CASES, best_local_us=335.0)
    assert near_limit(SimpleNamespace(), st) is None
    tight = [{**CASES[0], "median_us": 298.5}, {**CASES[1], "median_us": 18.8}]
    assert "合计只剩" in near_limit(SimpleNamespace(), State(best_local_cases=tight, best_local_us=335.0))


def test_case_deltas_flag_no_effect_and_mixed():
    obs = [{"role": "candidate", "worker": "local", "source_sha": "s", "result": {
        "cases": [{"name": "big", "median_us": 304.1}, {"name": "mid", "median_us": 30.9}],
        "reference_cases": [{"name": "big", "median_us": 304.0}, {"name": "mid", "median_us": 31.0}]}}]
    rows = case_deltas(obs, "s", "#0:-5 #1:-1")
    assert [r["verdict"] for r in rows] == ["不变", "不变"] and rows[0]["predicted"] == -5
    assert "不在关键路径上" in deltas_text(rows)
    obs[0]["result"]["cases"] = [{"name": "big", "median_us": 300.0}, {"name": "mid", "median_us": 33.0}]
    assert "只在受益的分派里保留" in deltas_text(case_deltas(obs, "s"))


def test_add_trap_keeps_format(tmp_path):
    path = tmp_path / "wins_traps.md"
    path.write_text("# x\n\n## wins\n- w1\n\n## traps\n- t1\n")
    add_trap(path, "- [无效] 换 store 指令 → 所有用例都没变")
    text = path.read_text()
    assert text.index("[无效]") < text.index("- t1") and "- w1" in text


def test_prediction_bias_needs_two_rounds():
    rows = [{"predicted_gain_us": 8.0, "actual_gain_us": -1.0}, {"predicted_gain_us": 6.0, "actual_gain_us": 0.5}]
    assert "平均预测能省 7.0" in prediction_bias_text(rows) and prediction_bias_text(rows[:1]) == ""


def test_port_round_picks_untried_copyable_reference(tmp_path, monkeypatch):
    from harness import refs
    folder = tmp_path / "problems/p"
    (folder / "scratch").mkdir(parents=True)
    cfg = SimpleNamespace(slug="p", dir=folder)
    monkeypatch.setattr(driver, "REPO", tmp_path)
    monkeypatch.setattr(driver, "forge_state", lambda: None)
    monkeypatch.setattr(refs, "load", lambda slug: [
        {"repo": "tensara/problems", "role": "spec", "status": "ok", "license": "NONE"},
        {"repo": "nolicense/x", "role": "seed", "status": "ok", "license": "NONE"},
        {"repo": "Dao-AILab/quack", "role": "oracle", "status": "ok", "license": "Apache-2.0", "why": "fast"}])
    monkeypatch.setattr(refs, "local_dir", lambda repo: tmp_path / "vendor/refs" / repo.replace("/", "__"))
    monkeypatch.setattr(refs, "files", lambda slug, roles: ["vendor/refs/Dao-AILab__quack/quack/softmax.py"])
    port = driver.next_port(cfg)
    assert port["repo"] == "Dao-AILab/quack" and port["files"] == ["vendor/refs/Dao-AILab__quack/quack/softmax.py"]
    driver.mark_ported(cfg, "Dao-AILab/quack")
    assert driver.next_port(cfg) is None


def test_copy_slower_than_kernel_is_not_a_floor():
    rows = headroom_rows(SimpleNamespace(), [{"name": "x", "median_us": 151.7, "copy_us": 167.1, "min_bytes": 536_870_912}])
    assert rows[0]["floor"] == pytest.approx(536_870_912 / 3.6e6, rel=1e-3)   # 不用比 kernel 还慢的拷贝
