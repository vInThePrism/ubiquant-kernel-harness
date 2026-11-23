import json
import os
from pathlib import Path
import sys

import pytest

from harness import preflight
from harness.local.compiler import build_cuda
from harness.loop import driver
from harness.loop.feedback import select_case
from harness.platform_exec.parsers import parse_submission_detail
from harness.profile.diagnose import report
from harness.profile.ncu_summary import parse_csv
from harness.schedule import ScheduleError, lower, validate
from tests.test_ncu import CSV

ROOT = Path(__file__).resolve().parents[1]
CUDA = ROOT / "problems/gemm-relu/solution/solution.cu"
CUTE = CUDA.with_suffix(".py")


@pytest.mark.parametrize("lang,path", [("cuda", CUDA), ("cute", CUTE)])
def test_schedule_reproducible_and_legal(lang, path):
    source, metadata = lower(path.read_text(), lang, required=True)
    assert source == path.read_text()
    plan = metadata["plan"]
    assert metadata["threads_per_cta"] == 32 * sum(plan["roles"].values())
    if lang == "cuda":
        assert metadata["declared_shared_bytes"] == 8704
        changed = source.replace("[64, 64, 16]", "[64, 64, 32]")
        result, _ = lower(changed, lang)
        assert "constexpr int KH_TILE_K = 32;" in result and "TK = KH_TILE_K" in result
    plan["algorithm"]["steps"].reverse()
    with pytest.raises(ScheduleError, match=r"steps\[0\].reads"):
        validate(plan)


@pytest.mark.parametrize("defect,match", [("ready", "missing"), ("reuse", "missing"),
    ("scope", "warp scope"), ("roles", "partition"), ("tma", "completion")])
def test_protocol_diagnostics(defect, match):
    _, meta = lower(CUDA.read_text(), "cuda")
    p = meta["plan"]
    if defect in ("ready", "reuse"):
        p["edges"] = [e for e in p["edges"] if e["kind"] != defect]
    elif defect == "scope":
        p["edges"][0]["scope"] = "warp"
    elif defect == "roles":
        p["roles"]["workers"] = 1
    else:
        p["buffers"]["A"]["copy"] = "tma"
    with pytest.raises(ScheduleError, match=match):
        validate(p)


def test_producer_consumer_tma():
    _, meta = lower(CUDA.read_text(), "cuda")
    plan = meta["plan"]
    plan.update(roles={"producer": 1, "consumer": 7})
    for buf in plan["buffers"].values():
        buf.update(slots=2, writer="producer", readers=["consumer"], copy="tma", completion={
            "kind": "mbarrier_tx", "barrier": "full", "phase": "slot_epoch", "expected_tx_bytes": 4096})
    for edge in plan["edges"]:
        edge["src"], edge["dst"] = ("producer", "consumer") if edge["kind"] == "ready" else ("consumer", "producer")
    assert validate(plan)[1] == 17408
    plan["edges"][0]["src"] = "consumer"
    with pytest.raises(ScheduleError):
        validate(plan)


def executable(path, code):
    path.write_text("#!" + sys.executable + "\n" + code)
    path.chmod(0o755)


def test_region_compile_repair_and_cached_artifact(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    executable(tmp_path / "nvcc", """
from pathlib import Path
import sys
if '--version' in sys.argv:
    print('fixture compiler')
elif 'BAD_FRAGMENT' in Path(sys.argv[-1]).read_text():
    print('solution.cu(42): error: invalid fragment', file=sys.stderr)
    sys.exit(1)
else:
    assert '-Xptxas=-v' in sys.argv
    print("ptxas info : Compiling entry function 'gemm' for 'sm_90a'")
    print("0 bytes stack frame, 4 bytes spill stores, 8 bytes spill loads")
    print("ptxas info : Used 96 registers, 8704 bytes smem")
    Path(sys.argv[sys.argv.index('-o')+1]).write_bytes(b'fixture')
""")
    executable(tmp_path / "cuobjdump", """print("Function : gemm\\n /*0040*/ @P0 HGMMA.64x64x16.F32 R4;\\n /*0080*/ UTMALDG.2D;")""")
    fragment = tmp_path / "draft"
    args = ["--file", str(CUDA), "--region", "epilogue", "--fragment", str(fragment)]
    fragment.write_text("BAD_FRAGMENT")
    assert preflight.main(args) == 2
    bad = json.loads(capsys.readouterr().out)
    assert bad["status"] == "compile_error" and bad["compiler"]["diagnostics"][0]["line"] == 42
    fragment.write_text("            if (c < M) C[(size_t)r * M + c] = 0.f;")
    assert preflight.main(args) == 0
    good = json.loads(capsys.readouterr().out)
    info = good["compiler"]
    assert good["source_sha"] == info["source_sha"] != bad["source_sha"]
    assert info["functions"]["gemm"]["spill_load_bytes"] == 8
    assert info["sass"]["static_sites"]["gemm"] == {"HGMMA": 1, "UTMALDG": 1}
    cache = tmp_path / "cache"
    first = build_cuda(CUDA, "sm_90a", cache)
    (tmp_path / "cuobjdump").unlink()
    assert build_cuda(CUDA, "sm_90a", cache) == first


def test_local_counter_evidence_preserves_launch_and_missing_metrics():
    rows = report(parse_csv(CSV))["launches"]
    assert [x["launch_id"] for x in rows] == ["0", "1", "2"]
    assert [x["metrics"]["gpu__time_duration.sum"] for x in rows] == [200, 100, 20]
    h = rows[0]["hypotheses"][0]
    assert h["alternative"] and h["experiment"]
    assert "dram__throughput.avg.pct_of_peak_sustained_elapsed" not in h["observed"]
    assert select_case([dict(name="big", median_us=100), dict(name="smaller", median_us=60)],
                       [dict(name="big", median_us=105), dict(name="smaller", median_us=40)])[0] == 1


def test_schedule_rejected_before_measurement(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "REPO", tmp_path)
    monkeypatch.setattr(driver, "ROUNDS_LOG", tmp_path / "archive/rounds.jsonl")
    cfg = driver.ProblemCfg("test", "contest", "cuda", "problems/test/kernel.cu", 100)
    cfg.dir.mkdir(parents=True)
    (tmp_path / cfg.solution).write_text(CUDA.read_text())
    monkeypatch.setattr(driver, "render_prompt", lambda *args: "")
    def agent(*args, candidate, **kwargs):
        candidate.write_text(CUDA.read_text().replace('"kind": "ready"', '"kind": "reuse"', 1))
        (cfg.dir / "round_report.md").write_text("hypothesis: try\nfrom_insight: H0\npredicted_total_us: 10")
        return 0
    monkeypatch.setattr(driver, "run_agent", agent)
    monkeypatch.setattr(driver, "evaluate", lambda *args: pytest.fail("invalid schedule reached evaluator"))
    result = driver.one_round(cfg, "fake", driver.State(), margin=.01, plateau_n=3, timeout_s=30)
    assert result["decision"] == "invalid" and "dependency" in result["reason"]


def test_platform_compiler_feedback_excludes_submitted_source():
    text = "Compile Error\nCompiler output\nkernel.cu(10): error: nope\nSubmitted code\nSECRET"
    result = parse_submission_detail(text)
    assert result["reason"] == "kernel.cu(10): error: nope"


@pytest.mark.parametrize("code,log,state", [(0, "ERROR SUMMARY: 0 errors", "passed"),
    (86, "Invalid __syncthreads", "finding"), (0, "could not instrument target", "unavailable")])
def test_sanitizer_requires_a_report(monkeypatch, tmp_path, code, log, state):
    from harness.local.sanitizer import probe
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    executable(tmp_path / "compute-sanitizer", f"import sys\nprint({log!r})\nsys.exit({code})")
    assert probe("synccheck", ["fixture"])["status"] == state
