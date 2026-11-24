"""Parent-vs-child feedback: schedule deltas (no GPU needed) and occupancy/smem counter deltas."""
from pathlib import Path

from harness.loop import driver
from harness.loop.feedback import collect_feedback, compact
from harness.schedule import lower, residency, schedule_delta

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "problems/gemm-relu/seeds/tma_pipeline.cu"


def deeper(src, stages):
    return src.replace('"stages": 3,', f'"stages": {stages},')


def test_schedule_delta_explains_deeper_pipeline():
    _, parent = lower(SEED.read_text(), "cuda")
    _, child = lower(deeper(SEED.read_text(), 6), "cuda")
    assert residency(parent)["ctas_by_smem"] == 4
    delta = schedule_delta(parent, child)
    assert delta["pipeline.ab.stages"] == [3, 6]
    assert delta["smem_bytes"] == [51200, 100352]
    assert delta["ctas_by_smem"] == [4, 2]
    assert "bytes_per_stage" not in str(delta)
    assert schedule_delta(parent, parent) == {} and schedule_delta(None, child) == {}


def test_collect_feedback_reports_schedule_delta_in_platform_mode(tmp_path):
    cfg = driver.ProblemCfg("gemm-relu", "contest", "cuda", "problems/gemm-relu/solution/solution.cu", 100)
    child = tmp_path / "child.cu"
    child.write_text(deeper(SEED.read_text(), 6))
    _, schedule = lower(child.read_text(), "cuda")
    fb = collect_feedback(cfg, child, schedule, [], "platform", lambda *a: {}, parent_source=SEED)
    assert fb["schedule_delta"]["ctas_by_smem"] == [4, 2]
    text = compact(fb)
    assert "schedule child vs parent:" in text and "pipeline.ab.stages 3→6" in text and "ctas_by_smem 4→2" in text


def test_compact_surfaces_occupancy_and_smem_counter_deltas():
    fb = dict(source_sha="0" * 64, schedule=None, compiler={"status": "compiled"}, profile={"status": "collected"},
              launch_deltas=[dict(kernel="k", delta={
                  "smsp__pcsamp_warps_issue_stalled_long_scoreboard": -120.0,
                  "launch__occupancy_limit_shared_mem": -2.0,
                  "launch__shared_mem_per_block_allocated": 49152.0,
                  "launch__waves_per_multiprocessor": 0.8,
                  "sm__warps_active.avg.pct_of_peak_sustained_active": -21.5,
                  "gpu__time_duration.sum": 14.0,
                  "sm__inst_executed.sum": 3.0})])
    line = [x for x in compact(fb).splitlines() if x.startswith("child minus parent")][0]
    for key in ("long_scoreboard", "occupancy_limit_shared_mem", "shared_mem_per_block", "waves", "warps_active", "duration"):
        assert key in line
    assert "inst_executed" not in line
