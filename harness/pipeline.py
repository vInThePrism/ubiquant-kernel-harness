"""Schedule v2: Hopper warp roles, N-stage mbarrier pipelines and named barriers.

The agent declares *what* the CTA does (which role loads, which role consumes,
how many stages, which buffers ride in each stage). This module lowers that
declaration to the mechanical parts that are easy to get wrong by hand:

* role layout: each role owns a contiguous range of warps, in declaration order;
  ``kh_role_<r>()`` tests membership, ``KH_SETMAXNREG_<r>()`` rebalances registers;
* pipelines: shared-memory storage (1024-byte aligned slots + full/empty barriers),
  ``stage``/``phase`` derived from one iteration counter, producer acquire/load/commit
  and consumer wait/release helpers;
* named barriers: IDs 1..15 and participant thread counts;
* a host-side tensor-map encoder reached through the runtime's driver entry point.

``check_protocol`` is an explicit-state model of the generated mbarrier protocol.
Tests run it for small stage counts; its parity rules are the same expressions that
the CUDA helpers use (``STAGE``/``FULL_PARITY``/``EMPTY_PARITY``).
"""
from collections import deque
import math
import re

SMEM_PER_SM = 228 * 1024          # H20 (docs/knowledge/h20-hopper.md)
SMEM_PER_CTA_MAX = 227 * 1024     # opt-in limit per block
SMEM_RESERVED_PER_CTA = 1024      # driver-reserved shared memory per resident CTA
STATIC_SMEM_MAX = 48 * 1024       # beyond this a kernel needs dynamic smem + opt-in
REGS_PER_SM = 65536
HBM_LATENCY_NS = 800              # 暂定：H20 带载 HBM 往返延迟，未在平台实测
MAX_NAMED_BARRIERS = 15           # ID 0 is __syncthreads

# The only places the stage/phase rule lives; codegen and the model use these.
STAGE = "it % stages"
FULL_PARITY = "(it / stages) & 1u"
EMPTY_PARITY = "((it / stages) & 1u) ^ 1u"




def stage_of(it, stages):
    return it % stages


def full_parity(it, stages):
    return (it // stages) & 1


def empty_parity(it, stages):
    return ((it // stages) & 1) ^ 1


class PipelineError(ValueError):
    pass


def require(test, path, expected):
    if not test:
        raise PipelineError(f"{path}: {expected}")


def _positive(n):
    return type(n) is int and 0 < n < 2**31


def _name(v):
    return isinstance(v, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}", v)


# --------------------------------------------------------------------------- roles

def role_layout(roles, version):
    """Ordered {role: {warp0, warps, regs, warpgroup_aligned}} in declaration order."""
    require(isinstance(roles, dict) and roles, "roles", "expected named roles")
    out, warp = {}, 0
    for key, spec in roles.items():
        path = f"roles.{key}"
        require(_name(key), path, "invalid role name")
        regs = None
        if type(spec) is int:
            require(_positive(spec), path, "expected a positive warp count")
            warps = spec
        else:
            require(version >= 2 and isinstance(spec, dict), path, "expected a warp count (v1) or a role object (v2)")
            unit = [k for k in ("warps", "warpgroups") if k in spec]
            require(len(unit) == 1 and set(spec) <= {unit[0] if unit else "", "regs"}, path,
                    "expected exactly one of warps/warpgroups, optionally regs")
            require(_positive(spec[unit[0]]), f"{path}.{unit[0]}", "expected a positive count")
            warps = spec[unit[0]] * (4 if unit[0] == "warpgroups" else 1)
            if "regs" in spec:
                regs = spec["regs"]
                require(type(regs) is int and 24 <= regs <= 256 and regs % 8 == 0, f"{path}.regs",
                        "setmaxnreg needs a multiple of 8 in [24, 256]")
        out[key] = dict(warp0=warp, warps=warps, regs=regs, warpgroup_aligned=warp % 4 == 0 and warps % 4 == 0)
        warp += warps
    require(len({k.upper() for k in out}) == len(out), "roles", "role names collide after upper-casing")
    return out


def register_budget(layout, threads, ctas_per_sm):
    """Check setmaxnreg requests; return (baseline, per-CTA register total)."""
    # The SM register file is split across 4 sub-partitions; warps are spread over them, so
    # the per-thread ceiling ptxas uses is set by the fullest partition (384 thr x 1 CTA -> 168).
    warps_per_partition = -(-((threads + 31) // 32) * ctas_per_sm // 4)
    baseline = min(255, REGS_PER_SM // 4 // (32 * warps_per_partition) // 8 * 8)
    if not any(r["regs"] for r in layout.values()):
        return baseline, None
    for key, r in layout.items():
        if r["regs"]:
            require(r["warpgroup_aligned"], f"roles.{key}.regs",
                    "setmaxnreg is warpgroup-wide: role must start on a warpgroup boundary and own whole warpgroups")
    total = sum(32 * r["warps"] * (r["regs"] or baseline) for r in layout.values())
    require(total * ctas_per_sm <= REGS_PER_SM, "roles",
            f"register budget {total} x {ctas_per_sm} CTA(s) exceeds {REGS_PER_SM} registers per SM")
    return baseline, total


# ----------------------------------------------------------------------- pipelines

def check_pipelines(plan, layout):
    """Validate v2 pipelines; return {name: summary} with shared-memory footprint."""
    pipes = plan.get("pipelines", {})
    require(isinstance(pipes, dict), "pipelines", "expected named pipelines")
    seen_buffers = set(plan["buffers"])
    out = {}
    for key, p in pipes.items():
        path = f"pipelines.{key}"
        require(_name(key) and isinstance(p, dict), path, "expected a named pipeline object")
        require(set(p) == {"stages", "producer", "consumer", "copy", "buffers"}, path,
                "expected fields stages producer consumer copy buffers")
        require(_positive(p["stages"]) and p["stages"] <= 32, path + ".stages", "expected 1..32 stages")
        for side in ("producer", "consumer"):
            require(p[side] in layout, f"{path}.{side}", "unknown role")
        require(p["producer"] != p["consumer"], path, "producer and consumer must be different roles")
        require(p["copy"] in ("tma", "cp_async"), path + ".copy", "pipelines support tma or cp_async")
        bufs = p["buffers"]
        require(isinstance(bufs, dict) and bufs, path + ".buffers", "expected {buffer: bytes_per_slot}")
        for b, n in bufs.items():
            require(_name(b) and b not in seen_buffers, f"{path}.buffers.{b}", "buffer names must be unique across the schedule")
            require(_positive(n) and n % (128 if p["copy"] == "tma" else 16) == 0, f"{path}.buffers.{b}",
                    "TMA slots must be multiples of 128 bytes; cp.async slots multiples of 16")
            seen_buffers.add(b)
        consumer, producer = layout[p["consumer"]], layout[p["producer"]]
        # Slots rounded to 1024 B so 128-byte swizzled TMA tiles stay legal in every stage.
        slot_bytes = {b: -(-n // 1024) * 1024 for b, n in bufs.items()}
        storage = p["stages"] * sum(slot_bytes.values()) + 16 * p["stages"]
        storage = -(-storage // 1024) * 1024
        out[key] = dict(stages=p["stages"], producer=p["producer"], consumer=p["consumer"], copy=p["copy"],
                        buffers=dict(bufs), bytes_per_stage=sum(bufs.values()),
                        full_arrivals=1 if p["copy"] == "tma" else 32 * producer["warps"],
                        empty_arrivals=consumer["warps"], storage_bytes=storage,
                        dynamic_smem_bytes=storage + 1024)
    return out


def check_named_barriers(plan, layout):
    bars = plan.get("named_barriers", {})
    require(isinstance(bars, dict) and len(bars) <= MAX_NAMED_BARRIERS, "named_barriers",
            f"expected at most {MAX_NAMED_BARRIERS} named barriers")
    out = {}
    for i, (key, members) in enumerate(bars.items(), start=1):
        path = f"named_barriers.{key}"
        require(_name(key), path, "invalid barrier name")
        require(isinstance(members, list) and members and all(m in layout for m in members)
                and len(set(members)) == len(members), path, "expected distinct declared roles")
        out[key] = dict(id=i, threads=32 * sum(layout[m]["warps"] for m in members), roles=members)
    return out


def advisories(pipes, ctas_per_sm, spec=None):
    """Little's law: bytes in flight per SM needed to cover HBM latency. Advisory only."""
    if spec is None:
        from harness.sol.specs import H20 as spec
    per_sm_bytes_per_ns = spec.dram_bw_tbs * 1e12 / spec.sms / 1e9
    need = HBM_LATENCY_NS * per_sm_bytes_per_ns
    out = []
    for key, p in pipes.items():
        in_flight = p["stages"] * p["bytes_per_stage"] * ctas_per_sm
        if in_flight < need:
            out.append(dict(pipeline=key, kind="latency-coverage", stages=p["stages"],
                            in_flight_bytes_per_sm=in_flight, needed_bytes_per_sm=round(need),
                            suggested_min_stages=math.ceil(need / (p["bytes_per_stage"] * ctas_per_sm)),
                            note=f"assumes {HBM_LATENCY_NS} ns latency and full HBM share per SM; "
                                 "compute-bound kernels may not need it"))
    return out


# --------------------------------------------------------------------------- codegen

def role_helpers(layout, block, threads, ctas_per_sm, baseline):
    g = [f"[[maybe_unused]] constexpr int KH_THREADS = {threads};\n",
         f"[[maybe_unused]] constexpr int KH_CTAS_PER_SM = {ctas_per_sm};\n",
         f"[[maybe_unused]] constexpr int KH_REG_BASELINE = {baseline};\n",
         f"#define KH_LAUNCH_BOUNDS __launch_bounds__({threads}, {ctas_per_sm})\n",
         "__device__ __forceinline__ unsigned kh_linear_tid() { return threadIdx.x + "
         f"{block[0]}u * (threadIdx.y + {block[1]}u * threadIdx.z); }}\n",
         "__device__ __forceinline__ unsigned kh_warp_id() { return __shfl_sync(0xffffffffu, kh_linear_tid() >> 5, 0); }\n",
         "__device__ __forceinline__ unsigned kh_lane_id() { return kh_linear_tid() & 31u; }\n"]
    for key, r in layout.items():
        up = key.upper()
        g += [f"[[maybe_unused]] constexpr int KH_ROLE_{up}_WARP0 = {r['warp0']};\n",
              f"[[maybe_unused]] constexpr int KH_ROLE_{up}_WARPS = {r['warps']};\n",
              f"__device__ __forceinline__ bool kh_role_{key}() {{ return kh_warp_id() - {r['warp0']}u < {r['warps']}u; }}\n",
              f"__device__ __forceinline__ unsigned kh_role_{key}_tid() {{ return kh_linear_tid() - {32 * r['warp0']}u; }}\n"]
        if r["regs"]:
            op = "inc" if r["regs"] > baseline else "dec"
            # sm_90a only; on a plain sm_90 build the rebalance silently becomes a no-op.
            g.append("#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n"
                     f'#define KH_SETMAXNREG_{key}() asm volatile("setmaxnreg.{op}.sync.aligned.u32 {r["regs"]};\\n" ::: "memory")\n'
                     f"#else\n#define KH_SETMAXNREG_{key}() ((void)0)\n#endif\n")
    return g


def barrier_helpers(bars):
    g = []
    for key, b in bars.items():
        for op in ("sync", "arrive"):
            g.append(f'#define KH_NBAR_{key}_{op.upper()}() asm volatile("bar.{op} %0, %1;" :: "n"({b["id"]}), '
                     f'"n"({b["threads"]}) : "memory")\n')
    return g


TENSOR_MAP_ENCODER = r"""
#include <cuda.h>
#include <cuda_runtime.h>
// Host: encode a tiled TMA descriptor without linking libcuda (dims/box innermost first).
typedef CUresult (*kh_encode_fn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
[[maybe_unused]] static inline bool kh_encode_tensor_map(CUtensorMap* map, CUtensorMapDataType dtype, int rank, const void* base,
                                        const cuuint64_t* dims, const cuuint64_t* byte_strides,
                                        const cuuint32_t* box, CUtensorMapSwizzle swizzle) {
    static kh_encode_fn fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) != cudaSuccess
            || q != cudaDriverEntryPointSuccess) return false;
        fn = (kh_encode_fn)p;
    }
    cuuint32_t elem[5] = {1, 1, 1, 1, 1};
    return fn(map, dtype, (cuuint32_t)rank, const_cast<void*>(base), dims, byte_strides, box, elem,
              CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
"""


def _tma_loads(key, buf):
    out = []
    for rank in range(1, 6):
        coords = ", ".join(f"int c{i}" for i in range(rank))
        ops = ", ".join(f"%{i + 2}" for i in range(rank))
        args = "".join(f', "r"(c{i})' for i in range(rank))
        out.append(f"""
    __device__ static void load_{buf}(Storage& s, unsigned it, const void* map, unsigned byte_offset, {coords}) {{
        unsigned st = {STAGE};
        asm volatile("cp.async.bulk.tensor.{rank}d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {{{ops}}}], [%{rank + 2}];"
                     :: "r"(sa(s.{buf}[st]) + byte_offset), "l"(map){args}, "r"(sa(&s.full[st])) : "memory");
    }}""")
    return "".join(out)


def _cp_async_copies(buf):
    return f"""
    // 16-byte cp.async into the current slot; pred=false zero-fills (out-of-bounds tails).
    __device__ static void copy16_{buf}(Storage& s, unsigned it, unsigned byte_offset, const void* src, bool pred = true) {{
        unsigned st = {STAGE};
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(sa(s.{buf}[st]) + byte_offset), "l"(src), "r"(pred ? 16 : 0) : "memory");
    }}"""


def pipeline_struct(key, p, layout):
    S = p["stages"]
    slots = "".join(f"        alignas(1024) unsigned char {b}[{S}][{-(-n // 1024) * 1024}];\n" for b, n in p["buffers"].items())
    accessors = "".join(f"    __device__ static unsigned char* {b}(Storage& s, unsigned it) {{ return s.{b}[{STAGE}]; }}\n"
                        f"    static constexpr unsigned bytes_{b} = {n};\n" for b, n in p["buffers"].items())
    tma = p["copy"] == "tma"
    if tma:
        acquire = f"""
    // Producer, ONE elected thread: wait until consumers freed this slot, then arm full[] for tx_bytes.
    __device__ static void producer_acquire(Storage& s, unsigned it) {{
        unsigned st = {STAGE};
        wait_parity(&s.empty[st], {EMPTY_PARITY});
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(&s.full[st])), "r"(tx_bytes) : "memory");
    }}
    __device__ static void producer_commit(Storage&, unsigned) {{}}  // TMA completes the phase via complete_tx"""
        moves = "".join(_tma_loads(key, b) for b in p["buffers"])
    else:
        acquire = f"""
    // Producer, ALL producer-role threads: wait until consumers freed this slot.
    __device__ static void producer_acquire(Storage& s, unsigned it) {{
        wait_parity(&s.empty[{STAGE}], {EMPTY_PARITY});
    }}
    // Producer, ALL producer-role threads, after issuing this stage's copies: full[] fires when they land.
    __device__ static void producer_commit(Storage& s, unsigned it) {{
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(sa(&s.full[{STAGE}])) : "memory");
    }}"""
        moves = "".join(_cp_async_copies(b) for b in p["buffers"])
    return f"""
// ---- pipeline {key}: {S} stages, {p['producer']} -> {p['consumer']}, {p['copy']} ----
struct KH_PIPE_{key} {{
    static constexpr unsigned stages = {S};
    static constexpr unsigned tx_bytes = {p['bytes_per_stage']};
    static constexpr unsigned full_arrivals = {p['full_arrivals']};
    static constexpr unsigned empty_arrivals = {p['empty_arrivals']};  // one per {p['consumer']} warp
    struct Storage {{
{slots}        alignas(8) unsigned long long full[{S}];
        alignas(8) unsigned long long empty[{S}];
    }};
    static constexpr int smem_bytes = (int)sizeof(Storage) + 1024;  // dynamic smem incl. realignment slack
    __device__ static Storage& storage(void* raw) {{
        return *reinterpret_cast<Storage*>((reinterpret_cast<unsigned long long>(raw) + 1023ull) & ~1023ull);
    }}
    __device__ static unsigned stage(unsigned it) {{ return {STAGE}; }}
    __device__ static unsigned phase(unsigned it) {{ return {FULL_PARITY}; }}
{accessors}    __device__ static unsigned sa(const void* p) {{ return (unsigned)__cvta_generic_to_shared(p); }}
    __device__ static void wait_parity(unsigned long long* bar, unsigned parity) {{
        unsigned done;
        do {{
            asm volatile("{{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }}"
                         : "=r"(done) : "r"(sa(bar)), "r"(parity) : "memory");
        }} while (!done);
    }}
    // ALL threads of the CTA, once, before any role branches.
    __device__ static void init(Storage& s) {{
        if (kh_linear_tid() == 0) {{
            for (unsigned i = 0; i < stages; ++i) {{
                asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(&s.full[i])), "r"(full_arrivals) : "memory");
                asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(&s.empty[i])), "r"(empty_arrivals) : "memory");
            }}
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }}
        __syncthreads();
    }}{acquire}{moves}
    // Consumer, ALL {p['consumer']} threads: block until stage `it` has landed.
    __device__ static void consumer_wait(Storage& s, unsigned it) {{ wait_parity(&s.full[{STAGE}], {FULL_PARITY}); }}
    // Consumer, ALL {p['consumer']} threads, after their LAST read of stage `it` (wgmma: after wgmma.wait_group).
    __device__ static void consumer_release(Storage& s, unsigned it) {{
        __syncwarp();
        if (kh_lane_id() == 0)
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(&s.empty[{STAGE}])) : "memory");
    }}
}};
"""


def generate(plan, layout, pipes, bars, baseline, threads):
    out = role_helpers(layout, plan["block"], threads, plan.get("ctas_per_sm", 1), baseline)
    out += barrier_helpers(bars)
    if any(p["copy"] == "tma" for p in pipes.values()):
        out.append(TENSOR_MAP_ENCODER)
    out += [pipeline_struct(k, p, layout) for k, p in pipes.items()]
    return out


# ---------------------------------------------------------------- source binding

RAW_SYNC = [
    (r"mbarrier\.", "hand-written mbarrier PTX"),
    (r"\bbar\.(sync|arrive|red)\b", "hand-written bar.sync/bar.arrive"),
    (r"\bbarrier\.(sync|arrive|cta)", "hand-written barrier PTX"),
    (r"setmaxnreg", "hand-written setmaxnreg"),
    (r"cp\.async\.bulk", "hand-written bulk/TMA copy"),
    (r"cp\.async\.mbarrier", "hand-written cp.async mbarrier arrive"),
    (r"fence\.mbarrier_init", "hand-written mbarrier init fence"),
    (r"cuda::(barrier|pipeline)|__pipeline_|__mbarrier_", "library barrier/pipeline API"),
]


def _strip_comments(code):
    return re.sub(r"/\*.*?\*/|//[^\n]*", lambda m: "\n" * m.group(0).count("\n"), code, flags=re.S)


def bind(body, layout, pipes, bars):
    """Require the implementation to use the generated protocol instead of its own."""
    code = _strip_comments(body)
    line = lambda pos: code.count("\n", 0, pos) + 1  # noqa: E731
    for pat, what in RAW_SYNC:
        if m := re.search(pat, code):
            raise PipelineError(f"source line +{line(m.start())} after @end-schedule: {what}; "
                                "declare it in the schedule and use the generated KH_* helper")
    for key, r in layout.items():
        if r["regs"]:
            require(f"KH_SETMAXNREG_{key}()" in code, f"roles.{key}", f"declared regs but KH_SETMAXNREG_{key}() is never called")
    if any(r["regs"] for r in layout.values()):
        require("KH_LAUNCH_BOUNDS" in code, "roles", "setmaxnreg needs the kernel to carry KH_LAUNCH_BOUNDS")
    for key in bars:
        require(re.search(rf"KH_NBAR_{key}_(SYNC|ARRIVE)\(\)", code), f"named_barriers.{key}", "declared but never used")
    for key, p in pipes.items():
        path, P = f"pipelines.{key}", f"KH_PIPE_{key}::"
        names = [f"KH_PIPE_{key}"] + re.findall(rf"\busing\s+(\w+)\s*=\s*KH_PIPE_{key}\s*;", code)
        scope = r"\b(?:" + "|".join(map(re.escape, names)) + r")::"
        find = lambda member: [m.start() for m in re.finditer(scope + member + r"\s*\(", code)]  # noqa: E731
        calls = {c: find(c) for c in ("init", "producer_acquire", "producer_commit", "consumer_wait", "consumer_release")}
        moves = {b: find(("load_" if p["copy"] == "tma" else "copy16_") + b) for b in p["buffers"]}
        needed = ["init", "producer_acquire", "consumer_wait", "consumer_release"] + (["producer_commit"] if p["copy"] == "cp_async" else [])
        for c in needed:
            require(calls[c], path, f"{P}{c}(...) is never called")
        for b, pos in moves.items():
            require(pos, f"{path}.buffers.{b}", f"no {('load_' if p['copy'] == 'tma' else 'copy16_') + b} fills this buffer")
            require(min(pos) > min(calls["producer_acquire"]), f"{path}.buffers.{b}", "first fill precedes producer_acquire")
        require(min(calls["init"]) < min(calls["producer_acquire"] + calls["consumer_wait"]), path, "init must precede the role loops")
        require(min(calls["consumer_wait"]) < min(calls["consumer_release"]), path, "consumer_release precedes consumer_wait")
        require(f"kh_role_{p['producer']}()" in code and f"kh_role_{p['consumer']}()" in code, path,
                f"branch on kh_role_{p['producer']}() / kh_role_{p['consumer']}() so each role runs its side")
        if p["dynamic_smem_bytes"] > STATIC_SMEM_MAX:
            require("cudaFuncAttributeMaxDynamicSharedMemorySize" in code, path,
                    f"storage needs {p['dynamic_smem_bytes']} B dynamic smem: opt in with cudaFuncSetAttribute")


# ------------------------------------------------------------------- model check

def check_protocol(stages, iterations, consumers=2, *, full_par=None, empty_par=None, stage=None, consumer_stage=None,
                   max_states=400_000):
    """Explore every interleaving of one TMA producer, async copy landings and `consumers`
    consumer warps running the generated helpers. Returns the number of states visited;
    raises PipelineError on a hazard (overwrite while read, stale read) or a deadlock."""
    full_par = full_par or full_parity
    empty_par = empty_par or empty_parity
    stage = stage or stage_of
    cstage = consumer_stage or stage
    S, N, C = stages, iterations, consumers

    def passes(bar, parity):  # try_wait.parity succeeds once the phase with that parity completed
        return bar[0] & 1 != parity

    def arrive(bar, count, tx=0):
        phase, pending, txc = bar
        pending, txc = pending - 1 if count else pending, txc + tx
        return (phase + 1, None, 0) if pending == 0 and txc == 0 else (phase, pending, txc)

    def norm(bar, init):
        return (bar[0], init if bar[1] is None else bar[1], bar[2])

    # state: producer (it, armed), in-flight copies, consumers ((it, holding)), full bars, empty bars, slot contents
    start = ((0, False), frozenset(), tuple((0, False) for _ in range(C)),
             tuple((0, 1, 0) for _ in range(S)), tuple((0, C, 0) for _ in range(S)), tuple(None for _ in range(S)))
    seen, todo = {start}, deque([start])
    while todo:
        prod, flight, cons, full, empty, slot = todo.popleft()
        nxt = []
        pit, armed = prod
        if pit < N:
            st = stage(pit, S)
            if not armed and passes(empty[st], empty_par(pit, S)):  # producer_acquire: wait empty, arm full (+tx)
                f = list(full)
                f[st] = norm(arrive(full[st], 1, tx=1), 1)
                nxt.append(((pit, True), flight, cons, tuple(f), empty, slot))
            elif armed:  # issue the TMA for this iteration
                nxt.append(((pit + 1, False), flight | {pit}, cons, full, empty, slot))
        for it in flight:  # an in-flight copy lands: writes the slot, then completes tx
            st = stage(it, S)
            for ci, (cit, holding) in enumerate(cons):
                if holding and cstage(cit, S) == st and cit != it:
                    raise PipelineError(f"stage {st}: copy for iteration {it} overwrites a slot consumer {ci} is reading (it={cit})")
            s, f = list(slot), list(full)
            s[st] = it
            ph, pend, txc = full[st]
            f[st] = norm((ph + 1, None, 0) if pend == 0 and txc - 1 == 0 else (ph, pend, txc - 1), 1)
            nxt.append((prod, flight - {it}, cons, tuple(f), empty, tuple(s)))
        for ci, (cit, holding) in enumerate(cons):
            if cit >= N:
                continue
            st, c = cstage(cit, S), list(cons)
            if not holding and passes(full[st], full_par(cit, S)):  # consumer_wait
                if slot[st] != cit:
                    raise PipelineError(f"stage {st}: consumer {ci} passed wait for iteration {cit} but slot holds {slot[st]}")
                c[ci] = (cit, True)
                nxt.append((prod, flight, tuple(c), full, empty, slot))
            elif holding:  # consumer_release
                e = list(empty)
                e[st] = norm(arrive(empty[st], 1), C)
                c[ci] = (cit + 1, False)
                nxt.append((prod, flight, tuple(c), full, tuple(e), slot))
        if not nxt and not (pit >= N and not flight and all(c[0] >= N for c in cons)):
            raise PipelineError(f"deadlock: producer it={pit}, consumers at {[c[0] for c in cons]}")
        for n in nxt:
            if n not in seen:
                seen.add(n)
                todo.append(n)
                if len(seen) > max_states:
                    raise PipelineError("model state space exceeded; use fewer stages or iterations")
    return len(seen)
