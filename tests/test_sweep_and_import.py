"""参数扫描与从平台复用最强提交。"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autosubmit.cli import import_best
from autosubmit.parsers import parse_list_language
from harness.loop import sweep as sw
from harness.loop.champion import official_champion
from harness.loop.driver import apply_sweep

SOURCE = """#define COLS 64 // @sweep 32,64,128
using V = float4;
constexpr int kRowGroups = 8; // @sweep 4,8
__global__ void k() {}
"""


def test_parse_render_and_finalize():
    knobs = sw.parse(SOURCE)
    assert [(k["name"], k["current"]) for k in knobs] == [("COLS", "64"), ("kRowGroups", "8")]
    grid, full = sw.plan(knobs)
    assert full and len(grid) == 6 and grid[0] == {"COLS": "64", "kRowGroups": "8"}
    text = sw.render(SOURCE, knobs, {"COLS": "128", "kRowGroups": "4"}, finalize=True)
    assert "#define COLS 128 // swept 32,64,128 -> 128\n" in text
    assert "kRowGroups = 4; // swept 4,8 -> 4\n" in text and "float4" in text and "@sweep" not in text


def test_large_grid_falls_back_to_one_knob_at_a_time(monkeypatch):
    monkeypatch.setenv("HARNESS_SWEEP_MAX", "6")
    knobs = sw.parse("#define A 1 // @sweep 1,2,3,4\n#define B 1 // @sweep 1,2,3,4\n")
    grid, full = sw.plan(knobs)
    assert not full and len(grid) == 7 and grid[0] == {"A": "1", "B": "1"}


def test_bad_marker_is_reported():
    with pytest.raises(ValueError, match="至少两个取值"):
        sw.parse("#define A 1 // @sweep 4\n")


class FakeGpu:
    def __init__(self, timing):
        self.timing, self.calls = timing, []

    def sweep(self, cfg, sources, case_index=None, reference=None):
        self.calls.append(len(sources))
        results = []
        for code in sources:
            knobs = {k["name"]: k["current"] for k in sw.parse(code.decode())}
            us = self.timing(knobs)
            results.append({"status": "Accepted", "total_us": us} if us else
                           {"status": "Compile Error", "msg": "too many registers"})
        return {"status": "ok", "results": results, "reference": {"status": "Accepted", "total_us": 50.0}}


def test_apply_sweep_writes_fastest_variant(tmp_path):
    candidate = tmp_path / "c.cu"
    candidate.write_text(SOURCE)
    timing = lambda k: None if k["COLS"] == "128" else 40 + int(k["COLS"]) / 8 + int(k["kRowGroups"])
    cfg = SimpleNamespace(gpu_worker=FakeGpu(timing))
    out = apply_sweep(cfg, candidate, 3, tmp_path / "missing.cu", [{"name": "a"}] * 4)
    text = candidate.read_text()
    assert "#define COLS 32 //" in text and "kRowGroups = 4;" in text and "@sweep" not in text
    assert "采用" in out["summary"] and "冠军：50.00" in out["summary"] and "Compile Error" in out["summary"]


def test_apply_sweep_combines_per_knob_winners(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_SWEEP_MAX", "6")
    candidate = tmp_path / "c.cu"
    candidate.write_text("#define A 1 // @sweep 1,2,3,4\n#define B 1 // @sweep 1,2,3,4\n")
    gpu = FakeGpu(lambda k: 100 - 3 * int(k["A"]) - 2 * int(k["B"]))
    apply_sweep(SimpleNamespace(gpu_worker=gpu), candidate, None, tmp_path / "x.cu")
    assert gpu.calls == [7, 1]  # 1 个当前值 + 3 + 3 个单参数变化，再补测合并组合
    assert candidate.read_text().startswith("#define A 4 //") and "#define B 4 //" in candidate.read_text()


def test_apply_sweep_without_markers_is_noop(tmp_path):
    candidate = tmp_path / "c.cu"
    candidate.write_text("__global__ void k() {}\n")
    assert apply_sweep(SimpleNamespace(gpu_worker=None), candidate, None, tmp_path / "x.cu") is None


class FakeExecutor:
    def __init__(self, rows, details):
        self.rows, self.details, self.read = rows, details, []

    def list_submissions(self, contest, problem):
        return self.rows

    def read_submission_source(self, sub_id):
        self.read.append(sub_id)
        return dict(self.details[sub_id])


def test_import_best_takes_fastest_accepted_with_source(tmp_path):
    (tmp_path / "problems/selu").mkdir(parents=True)
    rows = [{"submission_id": "slow", "status": "ACCEPTED", "total_us": 500, "lang": "cuda"},
            {"submission_id": "fast", "status": "ACCEPTED", "total_us": 390, "lang": "cuda"},
            {"submission_id": "wrong", "status": "WRONG_ANSWER", "total_us": 1, "lang": "cuda"},
            {"submission_id": "cute", "status": "ACCEPTED", "total_us": 100, "lang": "cute"}]
    details = {"fast": {"status": "ACCEPTED", "total_us": 392.99, "tests_passed": 5, "tests_total": 5,
                        "source": "// best\n", "cases": [{"name": "x", "runtime_us": 392.99}]}}
    ex = FakeExecutor(rows, details)
    res = import_best(ex, "practice-x", "selu", "cuda", repo=tmp_path)
    assert res["status"] == "IMPORTED" and ex.read == ["fast"]
    record = json.loads((tmp_path / "problems/selu/official_baseline.json").read_text())
    source = tmp_path / record["file"]
    assert source.read_text() == "// best\n"
    assert record["source_sha"] == hashlib.sha256(source.read_bytes()).hexdigest() and record["total_us"] == 392.99

    # 驱动从导入记录里认出冠军源码
    cfg = SimpleNamespace(slug="selu", contest="practice-x", lang="cuda", dir=tmp_path / "problems/selu")
    solution = cfg.dir / "solution/solution.cu"
    row, path = official_champion(tmp_path, cfg, solution)
    assert path == source.resolve() and row["total_us"] == 392.99


def test_import_best_reports_none():
    assert import_best(FakeExecutor([], {}), "c", "p", "cuda", repo=Path("/nonexistent"))["status"] == "NONE"


def test_list_language():
    assert parse_list_language("Accepted CUDA C++ • H20") == "cuda"
    assert parse_list_language("Accepted CuTe DSL • H20") == "cute"
    assert parse_list_language("Accepted • H20") is None
