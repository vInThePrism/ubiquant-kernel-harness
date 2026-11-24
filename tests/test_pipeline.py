"""Schedule v2: roles/warpgroups, generated N-stage mbarrier pipelines, source binding, budgets."""
import copy
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from harness.pipeline import (PipelineError, advisories, check_pipelines, check_protocol, role_layout,
                              register_budget)
from harness.schedule import ScheduleError, analyze, lower

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "problems/gemm-relu/seeds/tma_pipeline.cu"
NVCC = shutil.which("nvcc")


def seed_plan():
    _, meta = lower(SEED.read_text(), "cuda", required=True)
    return copy.deepcopy(meta["plan"])


def relower(plan, body=None):
    """Replace the seed's schedule JSON (and optionally its body) and lower again."""
    src = SEED.read_text()
    head, rest = src.split("// @parameters\n", 1)
    tail = rest.split("// @end-schedule\n", 1)[1]
    head = "// @schedule\n// " + json.dumps(plan) + "\n"
    return lower(head + "// @parameters\n// @end-schedule\n" + (tail if body is None else body), "cuda")


# --------------------------------------------------------------------------- protocol model

@pytest.mark.parametrize("stages", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("consumers", [1, 3])
def test_generated_protocol_is_safe_and_live(stages, consumers):
    assert check_protocol(stages, 2 * stages + 2, consumers) > 0


@pytest.mark.parametrize("mutant,match", [
    (dict(empty_par=lambda it, s: (it // s) & 1), "deadlock"),            # producer forgot the initial flip
    (dict(full_par=lambda it, s: ((it // s) & 1) ^ 1), "slot holds"),     # consumer passes before data lands
    (dict(consumer_stage=lambda it, s: (it + 1) % s), "slot holds|overwrites|deadlock"),  # consumer ring index off by one
])
def test_model_catches_hand_written_protocol_bugs(mutant, match):
    with pytest.raises(PipelineError, match=match):
        check_protocol(3, 8, 2, **mutant)


# ------------------------------------------------------------------------------ the seed

def test_seed_is_reproducible_and_reports_v2_structure():
    source, meta = lower(SEED.read_text(), "cuda", required=True)
    assert source == SEED.read_text()
    assert meta["pipelines"]["ab"] == dict(stages=3, producer="load", consumer="math", copy="tma",
                                           bytes_per_stage=16384, dynamic_smem_bytes=51200)
    assert meta["roles"]["math"] == dict(warp0=1, warps=8, regs=None)
    assert meta["reg_baseline"] == 168 and meta["advisories"] == []
    assert "struct KH_PIPE_ab" in source and "kh_role_load()" in source


@pytest.mark.skipif(not NVCC, reason="nvcc not on PATH")
def test_seed_compiles_for_sm90a(tmp_path):
    out = subprocess.run([NVCC, "-arch=sm_90a", "-ptx", str(SEED), "-o", str(tmp_path / "s.ptx")],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    ptx = (tmp_path / "s.ptx").read_text()
    assert ptx.count("cp.async.bulk.tensor.2d") == 2 and "mbarrier.try_wait.parity" in ptx


# ----------------------------------------------------------------------- source binding

@pytest.mark.parametrize("edit,match", [
    (lambda s: s.replace("Pipe::consumer_release(s, it);", ""), "consumer_release"),
    (lambda s: s.replace("Pipe::load_W(s, it, &map_w, 0, (int)(it * TK), col0);", ""), "load_W"),
    (lambda s: s.replace("Pipe::consumer_wait(s, it);",
                         'Pipe::consumer_wait(s, it); asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(0));'),
     "hand-written mbarrier"),
    (lambda s: s.replace("__syncwarp", "__syncwarp").replace("if (kh_role_math())", "if (true)"), "kh_role_math"),
    (lambda s: s.replace("cudaFuncAttributeMaxDynamicSharedMemorySize", "cudaFuncAttributeRequiredClusterWidth"),
     "dynamic smem"),
])
def test_body_must_use_generated_protocol(edit, match):
    with pytest.raises(ScheduleError, match=match):
        lower(edit(SEED.read_text()), "cuda")


def test_comments_do_not_count_as_raw_sync():
    src = SEED.read_text().replace("// Fallback for", "// mbarrier.try_wait is generated; bar.sync too\n// Fallback for")
    lower(src, "cuda")


# --------------------------------------------------------------------- roles & budgets

def test_role_layout_and_register_rebalance():
    layout = role_layout({"load": {"warpgroups": 1, "regs": 40}, "mma": {"warpgroups": 2, "regs": 232}}, 2)
    assert [(r["warp0"], r["warps"]) for r in layout.values()] == [(0, 4), (4, 8)]
    assert register_budget(layout, 384, 1) == (168, 128 * 40 + 256 * 232)
    with pytest.raises(PipelineError, match="register budget"):
        register_budget(role_layout({"load": {"warpgroups": 1, "regs": 240}, "mma": {"warpgroups": 2, "regs": 240}}, 2), 384, 1)
    with pytest.raises(PipelineError, match="warpgroup boundary"):
        register_budget(role_layout({"load": {"warps": 1}, "mma": {"warpgroups": 2, "regs": 232}}, 2), 288, 1)
    with pytest.raises(PipelineError, match="multiple of 8"):
        role_layout({"mma": {"warps": 4, "regs": 230}}, 2)
    with pytest.raises(PipelineError, match="v2"):
        role_layout({"mma": {"warps": 4}}, 1)


def warpgroup_plan(copy_kind="tma"):
    plan = seed_plan()
    plan.update(block=[384, 1, 1], roles={"load": {"warpgroups": 1, "regs": 40}, "mma": {"warpgroups": 2, "regs": 232}},
                named_barriers={"epi": ["mma"]})
    plan["pipelines"]["ab"].update(producer="load", consumer="mma", copy=copy_kind)
    return plan


WG_BODY = r"""
#include <cuda.h>
namespace {
using P = KH_PIPE_ab;
__global__ void KH_LAUNCH_BOUNDS k(const __grid_constant__ CUtensorMap ma, const __grid_constant__ CUtensorMap mw,
                                   const float* src, float* out, int iters) {
    extern __shared__ unsigned char raw[];
    P::Storage& s = P::storage(raw);
    P::init(s);
    if (kh_role_load()) {
        KH_SETMAXNREG_load();
        for (unsigned it = 0; it < (unsigned)iters; ++it) {
            P::producer_acquire(s, it);
            BODY_FILL
        }
    } else if (kh_role_mma()) {
        KH_SETMAXNREG_mma();
        float acc = 0.f;
        for (unsigned it = 0; it < (unsigned)iters; ++it) {
            P::consumer_wait(s, it);
            acc += reinterpret_cast<const float*>(P::A(s, it))[kh_role_mma_tid()];
            P::consumer_release(s, it);
        }
        KH_NBAR_epi_SYNC();
        out[kh_role_mma_tid()] = acc;
    }
}
}
extern "C" void solution(const float* src, float* out, size_t n) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, P::smem_bytes);
}
"""
TMA_FILL = ("if (kh_role_load_tid() == 0) { P::load_A(s, it, &ma, 0, 0, 0); P::load_W(s, it, &mw, 0, 0, 0); }")
CP_FILL = ("for (unsigned o = kh_role_load_tid() * 16; o < P::bytes_A; o += 128 * 16) P::copy16_A(s, it, o, src + o / 4);\n"
           "for (unsigned o = kh_role_load_tid() * 16; o < P::bytes_W; o += 128 * 16) P::copy16_W(s, it, o, src + o / 4);\n"
           "P::producer_commit(s, it);")


@pytest.mark.parametrize("kind,fill", [("tma", TMA_FILL), ("cp_async", CP_FILL)])
def test_warpgroup_setmaxnreg_named_barrier_codegen(tmp_path, kind, fill):
    source, meta = relower(warpgroup_plan(kind), WG_BODY.replace("BODY_FILL", fill))
    assert 'setmaxnreg.dec.sync.aligned.u32 40' in source and 'setmaxnreg.inc.sync.aligned.u32 232' in source
    assert '"n"(1), "n"(256)' in source  # epi barrier: id 1, 8 mma warps
    assert meta["named_barriers"]["epi"] == dict(id=1, threads=256, roles=["mma"])
    assert ("full_arrivals = 128" in source) == (kind == "cp_async")
    if NVCC:
        f = tmp_path / "k.cu"
        f.write_text(source)
        out = subprocess.run([NVCC, "-arch=sm_90a", "-c", str(f), "-o", str(tmp_path / "k.o")], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr


def test_setmaxnreg_requires_call_and_launch_bounds():
    body = WG_BODY.replace("BODY_FILL", TMA_FILL)
    with pytest.raises(ScheduleError, match="KH_SETMAXNREG_mma"):
        relower(warpgroup_plan(), body.replace("KH_SETMAXNREG_mma();", ""))
    with pytest.raises(ScheduleError, match="KH_LAUNCH_BOUNDS"):
        relower(warpgroup_plan(), body.replace("KH_LAUNCH_BOUNDS", ""))
    with pytest.raises(ScheduleError, match="never used"):
        relower(warpgroup_plan(), body.replace("KH_NBAR_epi_SYNC();", ""))


@pytest.mark.parametrize("change,match", [
    (lambda p: p["pipelines"]["ab"].update(stages=40), "1..32"),
    (lambda p: p["pipelines"]["ab"]["buffers"].update(A=8200), "multiples of 128"),
    (lambda p: p["pipelines"]["ab"].update(consumer="load"), "different roles"),
    (lambda p: p["pipelines"]["ab"].update(stages=15), "232448"),
    (lambda p: p.update(ctas_per_sm=5), "per SM"),
    (lambda p: p.update(version=1), "expected fields"),
    (lambda p: p.update(version=3), "expected 1 or 2"),
    (lambda p: p.update(named_barriers={f"b{i}": ["math"] for i in range(16)}), "at most 15"),
])
def test_v2_declaration_errors(change, match):
    plan = seed_plan()
    change(plan)
    with pytest.raises(ScheduleError, match=match):
        analyze(plan)


def test_stage_advisory_uses_littles_law():
    plan = seed_plan()
    plan["pipelines"]["ab"].update(stages=1)
    info = analyze(plan)
    (adv,) = info["advisories"]
    assert adv["kind"] == "latency-coverage" and adv["in_flight_bytes_per_sm"] == 16384
    assert adv["suggested_min_stages"] == 3  # ~41 KB needed at 800 ns x 51.6 B/ns per SM
    assert advisories(check_pipelines(seed_plan(), role_layout(seed_plan()["roles"], 2)), 2) == []
