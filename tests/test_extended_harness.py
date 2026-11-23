import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness.fpcheck import prove
from harness.loop.dispatch import compose, fit
from harness.loop.reducer import reduce_failure
from harness.loop.zoo import retrieve
from harness.map_ir import verify
from harness.profile.paired import compare
from harness.schedule import lower, ScheduleError
from harness.seal import seal
from harness.sol.problems import GEMM_RELU
from harness.tma import lower_tma

ROOT = Path(__file__).resolve().parents[1]
GEMM = ROOT / "problems/gemm-relu/solution/solution.cu"
AXPY = ROOT / "problems/axpy-u32/solution/solution.cu"


@pytest.mark.parametrize("instruction,diagnostic", [("KH_READY();","missing ready"), ("KH_REUSE();","missing reuse")])
def test_deleted_barrier_and_minimized_regression(instruction, diagnostic):
    broken = GEMM.read_text().replace(instruction, "", 1)
    with pytest.raises(ScheduleError, match=diagnostic) as error:
        lower(broken, "cuda")
    minimal = reduce_failure(broken, "cuda", str(error.value))
    assert minimal is not None and len(minimal) < len(broken)
    with pytest.raises(ScheduleError, match=diagnostic):
        lower(minimal, "cuda")


def test_tma_epoch_consistency():
    p = {"buffers":{"A":{"copy":"tma", "slots":2, "bytes_per_slot":128, "completion":{"expected_tx_bytes":128}}}}
    body = "KH_TMA_A::init(b); KH_TMA_A::issue(e,t,b,d,x,y); KH_TMA_A::wait(e,b); KH_TMA_A::release();"
    assert "expect_tx" in lower_tma(p, body)[0]
    with pytest.raises(ValueError, match="epoch"):
        lower_tma(p, body.replace("wait(e,b)", "wait(e+1,b)"))


def test_sealed_prefix():
    assert seal("if (n) { f(x", "cuda").strip() == "if (n) { f(x);}"
    compile(seal("if x:", "cute"), "<fragment>", "exec")


def test_cc_proof():
    src = AXPY.read_text().replace("3*x+y","x+x+x+y")
    assert "(((" in verify(src, "3*x+y")
    with pytest.raises(ValueError, match="mismatch"):
        verify(src, "2*x+y")


def test_fp_proof():
    try:
        assert prove("relu(acc+bias)", "relu(acc+bias)") == "equivalent"
        assert prove("relu(acc)", "relu(bias)") == "counterexample"
    except OSError:
        pytest.skip("libz3 unavailable")


def test_dispatch_threshold_and_lowering():
    a = {c.name: (1 if c.dims["B"] <= 512 else 10) for c in GEMM_RELU.cases}
    b = {k:11-v for k,v in a.items()}
    cost, axis, threshold, _, _ = fit([("a",a),("b",b)])
    assert (cost,axis,threshold) == (6,"B",512)
    source = compose([GEMM,GEMM], axis, threshold, GEMM)
    assert source.count('extern "C"') == 1 and "if (B <= 512)" in source
    assert lower(source,"cuda")[0] == source


def test_cross_problem_zoo(tmp_path):
    sha = hashlib.sha256(GEMM.read_bytes()).hexdigest()
    p = tmp_path / "archive/candidates/gemm-relu/1.cu"
    p.parent.mkdir(parents=True)
    p.write_bytes(GEMM.read_bytes())
    (tmp_path/"archive/rounds.jsonl").write_text(json.dumps(dict(slug="gemm-relu", ts="1", decision="keep", lang="cuda", candidate_sha=sha)))
    hit, = retrieve(tmp_path, SimpleNamespace(slug="axpy-u32",lang="cuda"), AXPY)
    assert "map" in hit[1]


def test_ambiguous_launches_do_not_create_deltas():
    a = dict(kernel="k",launch_id="0",metrics={"reg":3})
    b = dict(kernel="k",launch_id="0",metrics={"reg":5})
    assert compare({"launches":[a]}, {"launches":[b]})[0]["delta"] == {"reg":2}
    assert compare({"launches":[a,a]}, {"launches":[b]}) == []


def test_memory_trace_captures_transient_raw_workspace():
    import sqlite3
    from harness.local.memory import summarize
    db = sqlite3.connect(":memory:")
    db.executescript("""
    create table NVTX_EVENTS(start,end,text,textId);
    create table StringIds(id,value);
    insert into NVTX_EVENTS values(10,20,'harness_workspace',null);
    create table ENUM_CUDA_MEM_KIND(id,label);
    insert into ENUM_CUDA_MEM_KIND values(1,'Device');
    create table ENUM_CUDA_DEV_MEM_EVENT_OPER(id,label);
    insert into ENUM_CUDA_DEV_MEM_EVENT_OPER values(1,'Allocation'),(2,'Release');
    create table CUDA_GPU_MEMORY_USAGE_EVENTS(start,globalPid,deviceId,contextId,address,bytes,memKind,memoryOperationType);
    insert into CUDA_GPU_MEMORY_USAGE_EVENTS values(1,1,0,1,16,100,1,1),(12,1,0,1,32,77,1,1),(18,1,0,1,32,77,1,2);
    """)
    assert summarize(db) == dict(traced_process_peak_bytes=177,candidate_incremental_peak_bytes=77)


def test_parallel_beam_generation_isolated(tmp_path, monkeypatch):
    from threading import Barrier
    from harness.loop import beam, driver
    repo = tmp_path
    monkeypatch.setattr(driver, "REPO", repo)
    monkeypatch.setattr(driver, "render_prompt", lambda *args: "")
    archive = repo / "archive/candidates/demo"
    archive.mkdir(parents=True)
    seed = archive / "0.cu"
    seed.write_bytes(GEMM.read_bytes())
    cfg = SimpleNamespace(slug="demo",solution="problems/demo/solution.cu",dir=repo/"problems/demo")
    row = dict(ts="0",slug="demo",candidate_sha=hashlib.sha256(seed.read_bytes()).hexdigest(),
               status="ACCEPTED",decision="keep",total_us=100)
    barrier = Barrier(2)
    def generate(agent, prompt, timeout, log, cfg, outputs, *, rounds, seed, candidate, destinations):
        barrier.wait(timeout=3)
        candidate.write_text(seed.read_text() + "// " + prompt)
        destinations["problems/demo/round_report.md"].write_text("hypothesis: " + prompt.split()[-1])
        return 0
    monkeypatch.setattr(driver, "run_agent", generate)
    results = beam.proposals(cfg, driver.State(recent=[row]), ["a"], ["tiling","fusion"],2,4,5)
    assert [record[-1]["hypothesis"] for _, record in results] == ["tiling","fusion"]
    assert results[0][1][1] != results[1][1][1]


def test_holdout_replay():
    import runpy
    cases = runpy.run_path(str(ROOT / "problems/gemm-relu/holdout.py"))["cases"]
    assert cases(42) == cases(42) and cases(42) != cases(43)
    assert {c["distribution"] for c in cases(42)} == {"sparse","cancellation"}


def test_opcode_instances_remain_per_launch():
    from harness.profile.ncu_summary import parse_csv
    csv = '''"ID","Kernel Name","gpu__time_duration.sum","sass__inst_executed_per_opcode"
"","","ns","inst"
"0","gemm","1000","HGMMA:12; UTMALDG:4"
"1","gemm","2000","HGMMA:2"'''
    assert [r["executed_opcodes"] for r in parse_csv(csv)] == [{"HGMMA":12,"UTMALDG":4},{"HGMMA":2}]
