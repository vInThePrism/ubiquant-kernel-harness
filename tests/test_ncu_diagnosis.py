"""ncu → 指纹、确定性诊断、处方、自动复盘、ncu 自带规则与源码热点解析。"""
from pathlib import Path
from types import SimpleNamespace

from harness.loop import diagmem
from harness.profile import memdiag
from harness.profile.rules import parse_rules, parse_source_hotspots, top_rules

T = "gpu__time_duration.sum"


def launch(**m):
    base = {T: 20.0, "launch__grid_size": 512, "launch__block_size": 256,
            "launch__occupancy_limit_registers": 3, "launch__occupancy_limit_shared_mem": 6,
            "launch__occupancy_limit_blocks": 32, "launch__occupancy_limit_warps": 8}
    base.update(m)
    return {"launch_id": "0", "kernel": "k", "metrics": base}


def profile(*launches):
    return {"status": "collected", "launches": list(launches)}


CASE = {"name": "shape=(512, 16384)", "min_bytes": 64e6, "in_bytes": 32e6}


def test_fingerprint_aggregates_and_uses_78_sms():
    fp = memdiag.fingerprint(profile(launch(**{"dram__bytes_read.sum": 64e6, "dram__bytes_write.sum": 32e6,
                                               memdiag.DRAM_PCT: 70.0})), CASE)
    assert fp["overfetch"] == 1.5 and fp["bytes_mb"] == 96.0
    assert fp["resident"] == 3 and fp["limiter"] == "寄存器"
    assert abs(fp["waves"] - 512 / (78 * 3)) < 1e-3


def test_diagnose_traffic_two_pass():
    fp = memdiag.fingerprint(profile(launch(**{"dram__bytes_read.sum": 96e6, "dram__bytes_write.sum": 32e6,
                                               memdiag.DRAM_PCT: 88.0,
                                               "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct": 100})), CASE)
    d = memdiag.diagnose(fp)
    assert d["category"] == "traffic" and [p["id"] for p in d["prescriptions"]] == ["P-onepass", "P-traffic"]
    assert "overfetch" in d["focus"] and len(d["focus"]) <= 4


def test_diagnose_parallelism_latency_resource_limit():
    bytes_ok = {"dram__bytes_read.sum": 32e6, "dram__bytes_write.sum": 32e6}
    par = memdiag.diagnose(memdiag.fingerprint(profile(launch(**bytes_ok, **{memdiag.DRAM_PCT: 60.0,
                                                                             "launch__grid_size": 64})), CASE))
    assert par["category"] == "parallelism" and par["prescriptions"][0]["id"] == "P-split"
    res = memdiag.diagnose(memdiag.fingerprint(profile(launch(**bytes_ok, **{
        memdiag.DRAM_PCT: 60.0, memdiag.OCC: 30.0, "launch__grid_size": 4096})), CASE))
    assert res["category"] == "resource" and res["prescriptions"][0]["id"] == "P-regs"
    lat = memdiag.diagnose(memdiag.fingerprint(profile(launch(**bytes_ok, **{
        memdiag.DRAM_PCT: 60.0, memdiag.OCC: 80.0, "launch__grid_size": 4096,
        memdiag.STALL.format("long_scoreboard"): 45.0})), CASE))
    assert lat["category"] == "latency" and lat["prescriptions"][0]["id"] == "P-ilp"
    lim = memdiag.diagnose(memdiag.fingerprint(profile(launch(**bytes_ok, **{memdiag.DRAM_PCT: 92.0})), CASE))
    assert lim["category"] == "at_limit" and lim["prescriptions"][0]["id"] == "P-l2"   # 输入 32 MB ≤ L2


def test_diagnose_small_case_and_spill_and_dead_filter():
    small = memdiag.diagnose(memdiag.fingerprint(profile(launch(**{T: 4.0, memdiag.DRAM_PCT: 40.0})), CASE))
    assert small["category"] == "launch"
    spill = memdiag.diagnose(memdiag.fingerprint(profile(launch(**{
        memdiag.DRAM_PCT: 60.0, "smsp__sass_inst_executed_op_local_ld.sum": 1024})), CASE))
    assert spill["prescriptions"][0]["id"] == "P-spill"
    fp = memdiag.fingerprint(profile(launch(**{"dram__bytes_read.sum": 32e6, "dram__bytes_write.sum": 32e6,
                                               memdiag.DRAM_PCT: 60.0, memdiag.OCC: 80.0, "launch__grid_size": 4096})), CASE)
    assert [p["id"] for p in memdiag.diagnose(fp, dead={"P-ilp"})["prescriptions"]][0] == "P-async"


def test_render_full_and_brief():
    fp = memdiag.fingerprint(profile(launch(**{"dram__bytes_read.sum": 96e6, "dram__bytes_write.sum": 32e6,
                                               memdiag.DRAM_PCT: 88.0})), CASE)
    d = memdiag.diagnose(fp)
    rules = [{"kind": "OPT", "speedup": 33.0, "text": "uncoalesced global loads", "category": "traffic"}]
    hot = [{"line": "42", "source": "float4 v = x[i];", "share": 61.0}]
    text = memdiag.render(d, fp, rules, hot)
    assert "[traffic]" in text and "与上面的判断一致" in text and "第 42 行" in text and "P-onepass" in text
    brief = memdiag.brief_text(text)
    assert "[traffic]" in brief and "P-onepass" not in brief and "第 42 行" not in brief
    assert len(text) < 1800


def test_predicted_metrics_and_reflection_table():
    pred = memdiag.parse_predicted_metrics("#3 occupancy 30→50, dram_pct 71->85")
    assert pred == {"case_index": 3, "metrics": {"occ": (30.0, 50.0), "dram_pct": (71.0, 85.0)}}
    parent = {"case": "c", "occ": 30.0, "dram_pct": 71.0, "time_us": 25.0}
    moved = {"case": "c", "occ": 48.0, "dram_pct": 83.0, "time_us": 24.0}
    still = {"case": "c", "occ": 31.0, "dram_pct": 71.0, "time_us": 25.0}
    assert memdiag.reflect(pred, parent, moved, True, "P-regs")["verdict"] == "effective"
    assert memdiag.reflect(pred, parent, moved, False, "P-regs")["verdict"] == "wrong_bottleneck"
    assert memdiag.reflect(pred, parent, still, False, "P-regs")["verdict"] == "not_applied"
    assert memdiag.reflect(pred, parent, still, True, None)["verdict"] == "lucky"
    assert memdiag.reflect({}, parent, moved, True) is None


def test_diagmem_records_dead_prescription(tmp_path):
    r = {"verdict": "wrong_bottleneck", "label": "x", "details": ["occ 30→48 ✓"], "prescription": "P-regs", "case": "c"}
    diagmem.record(tmp_path, r, "archive/candidates/rms-norm/1.cu")
    assert diagmem.dead_for(tmp_path, "c") == {"P-regs"}
    text = diagmem.memory_text(tmp_path)
    assert "P-regs" in text and "archive/candidates/rms-norm/1.cu" in text
    diagmem.append_fingerprint(tmp_path, {"case": "c", "time_us": 24.8, "dram_pct": 88.0}, "冠军")
    assert "DRAM 吞吐 88% 峰值" in (tmp_path / "fingerprints.md").read_text()


DETAILS = """
  rms_norm_kernel(float const *, float *, int) (512, 1, 1)x(256, 1, 1), Context 1, Stream 7, Device 0, CC 9.0
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Throughput                   %        71.20
    ----------------------- ----------- ------------

    OPT   Est. Speedup: 12.5%
          The grid for this launch is configured to execute only 512 blocks, which is less than the GPU's 78
          multiprocessors times the resident blocks. This can underutilize some SMs.

    Section: Occupancy
    OPT   Est. Local Speedup: 40.1%
          The 8.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the
          hardware maximum of 16. This kernel's theoretical occupancy (50.0%) is limited by the number of required
          registers.
    INF   Check the Source Counters section.
"""


def test_parse_ncu_rules_with_speedups():
    kernels = parse_rules(DETAILS)
    assert len(kernels) == 1
    rules = top_rules(kernels[0])
    assert [r["speedup"] for r in rules] == [40.1, 12.5]
    assert rules[0]["category"] == "resource" and rules[1]["category"] == "parallelism"
    assert "theoretical occupancy" in rules[0]["text"] and "Est." not in rules[0]["text"]


SOURCE = '''"# Address","Source","Warp Stall Sampling (All Samples)","Warp Stall Sampling (Not-issued Samples)"
"40","  float acc = 0.f;","0","0"
"42","  float4 v = in[row * n4 + i];","610","580"
"57","  out[i] = v.x * inv;","290","200"
"60","  __syncthreads();","100","90"
'''


def test_parse_source_hotspots():
    hot = parse_source_hotspots(SOURCE)
    assert [h["line"] for h in hot] == ["42", "57", "60"] and hot[0]["share"] == 61.0


def test_feedback_compact_uses_diagnosis_block():
    from harness.loop.feedback import compact
    fp = memdiag.fingerprint(profile(launch(**{"dram__bytes_read.sum": 96e6, "dram__bytes_write.sum": 32e6,
                                               memdiag.DRAM_PCT: 88.0})), CASE)
    fb = {"source_sha": "a" * 64, "schedule": None, "compiler": {"tool": "nvcc", "status": "compiled"},
          "profile": {**profile(launch(**{memdiag.DRAM_PCT: 88.0})), "case": CASE["name"], "ncu_rules": [], "hotspots": []},
          "fingerprint": fp, "diagnosis": memdiag.diagnose(fp),
          "parent_fingerprint": {**fp, "overfetch": 2.5, "time_us": 30.0}}
    text = compact(fb)
    assert "ncu 诊断" in text and "候选 vs 冠军" in text and "多搬比例 2.5→2" in text


def test_prescription_of_follows_swept_variant(tmp_path):
    from harness.loop.driver import prescription_of
    src = tmp_path / "c.cu"
    src.write_text("constexpr int kVariant = 2; // swept kVariant -> 2\n")
    assert prescription_of({"prescription": "P-ilp, P-async", "variants": "0=冠军; 1=P-ilp; 2=P-async"}, src) == "P-async"
    assert prescription_of({"prescription": "P-ilp"}, src) == "P-ilp"
    assert prescription_of({}, src) is None


def test_profile_cli_adds_rules_hotspots_and_cold_times(tmp_path, monkeypatch):
    import json, os, subprocess, sys
    from tests.test_ncu import CSV
    (tmp_path / "details.txt").write_text(DETAILS)
    (tmp_path / "source.csv").write_text(SOURCE)
    (tmp_path / "raw.csv").write_text(CSV)
    ncu = tmp_path / "ncu"
    ncu.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
d = Path({str(tmp_path)!r})
a = sys.argv
if '--query-metrics-mode' in a:
    print('gpu__time_duration.sum sm__throughput.avg.pct_of_peak_sustained_elapsed dram__throughput.avg.pct_of_peak_sustained_elapsed')
elif '-o' in a:
    assert any(x.startswith('--section=') for x in a) and '--cache-control=none' in a
    Path(a[a.index('-o') + 1] + '.ncu-rep').write_text('rep')
elif '-i' in a and 'details' in a:
    print((d / 'details.txt').read_text())
elif '-i' in a and 'source' in a:
    print((d / 'source.csv').read_text())
else:
    print((d / 'raw.csv').read_text())
""")
    ncu.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    root = Path(__file__).resolve().parents[1]
    p = subprocess.run([sys.executable, "-m", "harness.profile", "--json", "--", "python", "worker"],
                       cwd=root, env=env, capture_output=True, text=True)
    data = json.loads(p.stdout.strip().splitlines()[-1])
    assert data["status"] == "collected"
    assert data["ncu_rules"][0]["speedup"] == 40.1
    assert data["hotspots"][0]["line"] == "42"
    assert all("cold_us" in launch for launch in data["launches"])


def test_reflect_round_records_and_fingerprints(tmp_path, monkeypatch):
    from harness.loop import driver
    monkeypatch.setattr(driver, "REPO", tmp_path)
    cfg = SimpleNamespace(dir=tmp_path / "problems/p", slug="p")
    cfg.dir.mkdir(parents=True)
    cand = tmp_path / "archive/candidates/p/1.cu"
    cand.parent.mkdir(parents=True)
    cand.write_text("// x\n")
    sink = {"fingerprint": {"case": "c", "occ": 48.0, "time_us": 24.0},
            "parent_fingerprint": {"case": "c", "occ": 30.0, "time_us": 25.0}}
    rec = {"ts": "1795725608359948000", "hypothesis": "压寄存器"}
    text = driver.reflect_round(cfg, rec, {"prescription": "P-regs"},
                                memdiag.parse_predicted_metrics("#3 occupancy 30→50"), sink,
                                [{"name": "c", "verdict": "不变", "delta": 0.0}], cand)
    assert "瓶颈不在这里" in text and rec["reflection"]["verdict"] == "wrong_bottleneck"
    assert diagmem.dead_for(cfg.dir, "c") == {"P-regs"}
    assert "r948000 压寄存器" in (cfg.dir / "fingerprints.md").read_text()


def test_fingerprint_library_profiles_each_source_once(tmp_path, monkeypatch):
    from harness.loop import driver
    monkeypatch.setattr(driver, "REPO", tmp_path)
    monkeypatch.delenv("HARNESS_NCU", raising=False)
    pd = tmp_path / "problems/p"
    (pd / "variants").mkdir(parents=True)
    (pd / "solution").mkdir()
    (pd / "solution/solution.cu").write_text("// champ\n")
    (pd / "variants/r1_v1.cu").write_text("// v1\n")
    cfg = SimpleNamespace(dir=pd, slug="p", solution="problems/p/solution/solution.cu", gpu_worker=None)
    st = SimpleNamespace(best_local_cases=[{"name": "c", "median_us": 25.0, "min_bytes": 64e6}], recent=[])
    calls = []
    monkeypatch.setattr(driver, "headroom_rows", lambda *a: [])
    monkeypatch.setattr(driver, "cached_profile", lambda cfg, f, i, c: calls.append(f.name) or profile(
        launch(**{memdiag.DRAM_PCT: 80.0})))
    assert driver.fingerprint_library(cfg, st) == ["冠军", "写法库 r1_v1.cu"]
    assert driver.fingerprint_library(cfg, st) == [] and len(calls) == 2
    assert (pd / "fingerprints.md").read_text().count("DRAM 吞吐 80% 峰值") == 2
