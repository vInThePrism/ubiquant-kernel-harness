"""换写法轮：触发条件、prompt、实测记录。"""
from types import SimpleNamespace

from harness.loop.driver import State, record_structures, structure_round_due, structure_text

CASES = [{"name": "(512, 16384)", "median_us": 25.3, "min_bytes": 67_108_864, "args": ["in(512, 16384) float32"]},
         {"name": "(1024, 1024)", "median_us": 7.3, "min_bytes": 8_388_608, "args": ["in(1024, 1024) float32"]}]


def test_structure_round_every_other_round(monkeypatch, tmp_path):
    monkeypatch.delenv("HARNESS_STRUCTURE_EVERY", raising=False)
    cfg = SimpleNamespace(gpu_worker=object(), dir=tmp_path, slug="rms-norm")
    assert structure_round_due(cfg, State(best_local_cases=CASES, n_rounds=4))
    assert not structure_round_due(cfg, State(best_local_cases=CASES, n_rounds=5))
    assert structure_round_due(cfg, State(best_local_cases=CASES, n_rounds=5, no_gain_rounds=2))
    monkeypatch.setenv("HARNESS_STRUCTURE_EVERY", "0")
    assert not structure_round_due(cfg, State(best_local_cases=CASES, n_rounds=4))


def test_structure_text_targets_largest_headroom_and_forbids_table(tmp_path):
    cfg = SimpleNamespace(gpu_worker=object(), dir=tmp_path, slug="rms-norm")
    text = structure_text(cfg, State(best_local_cases=CASES))
    assert "#0 (512, 16384)" in text and "screen_case_index: 0" in text
    assert "kVariant" in text and "不要按某个测试用例的精确元素总数" in text and "通用兜底路径" in text


def test_record_structures_keeps_measured_facts(tmp_path):
    cfg = SimpleNamespace(dir=tmp_path, slug="p", solution="problems/p/solution/solution.cu")
    rows = [{"label": "kVariant=0", "us": 25.3}, {"label": "kVariant=1", "us": 22.1, "chosen": True},
            {"label": "kVariant=2", "us": None, "status": "Compile Error"}]
    record_structures(cfg, {"ts": "1795716000123456"}, {"variants": "0=CTA 一行; 1=cluster 拆行; 2=TMA 流水"}, rows, 0)
    text = (tmp_path / "structures.md").read_text()
    assert "cluster 拆行 · 22.10 μs（本轮最快）" in text and "TMA 流水 · 失败（Compile Error）" in text
    assert "archive/candidates/p/1795716000123456" in text


def test_variant_library_saved_and_reused(tmp_path, monkeypatch):
    import json
    from harness import refs
    from harness.loop import driver
    monkeypatch.setattr(driver, "REPO", tmp_path)
    folder = tmp_path / "problems/p"
    (folder / "scratch").mkdir(parents=True)
    cfg = SimpleNamespace(dir=folder, slug="p", solution="problems/p/solution/solution.cu")
    ts = "1795716000123456"
    cand = tmp_path / "archive/candidates/p" / (ts + ".cu")
    cand.parent.mkdir(parents=True)
    cand.write_text("constexpr int kVariant = 1; // swept 0,1,2 -> 1\nint body;\n")
    monkeypatch.setattr(refs, "load", lambda slug: [{"repo": "Dao-AILab/quack"}, {"repo": "pytorch/pytorch"}])
    rows = [{"label": "kVariant=0", "us": 25.3}, {"label": "kVariant=1", "us": 22.1, "chosen": True},
            {"label": "kVariant=2", "us": None, "status": "Wrong Answer"}]
    record_structures(cfg, {"ts": ts}, {"variants": "0=库写法; 1=quack cluster 拆行; 2=新结构"}, rows, 3)
    v0 = folder / "variants" / "r123456_v0.cu"
    assert v0.read_text().startswith("constexpr int kVariant = 0;")          # 开关固定成自己
    assert not (folder / "variants" / "r123456_v2.cu").exists()              # 失败的不入库
    assert json.loads((folder / "scratch/port.json").read_text())["tried"] == ["Dao-AILab/quack"]
    lib = driver.library_text(cfg, 3)
    assert lib.index("22.10") < lib.index("25.30") and "problems/p/variants/r123456_v1.cu" in lib
    assert "还没有入库" in driver.library_text(cfg, 0) or "另有" in driver.library_text(cfg, 0)


def test_ref_index_lists_kernels_with_line_ranges(tmp_path):
    from harness.loop.refindex import entries
    f = tmp_path / "k.cu"
    f.write_text("#include <x>\n__global__ void foo(float* a,\n  int n) {\n}\n__device__ float bar(float x) {\n return x; }\n")
    got = entries(f)
    assert got[0][:3] == (2, 4, "foo") and got[1][2] == "bar"
