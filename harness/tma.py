"""Lower a converged CTA-local two-dimensional TMA load cycle to Hopper PTX.

The caller supplies a 128-byte aligned shared tile array, an 8-byte aligned
shared barrier array, and a tensor map whose box transfers exactly tx_bytes.
Every thread enters init/load/release in the same order, starting at epoch 0.
"""
import re


def helpers(key, slots, byte_count):
    return f"""
struct KH_TMA_{key} {{
    static constexpr int slots = {slots};
    static constexpr int tx_bytes = {byte_count};
    __device__ static unsigned addr(const void* p) {{ return (unsigned)__cvta_generic_to_shared(p); }}
    __device__ static bool leader() {{ return !(threadIdx.x || threadIdx.y || threadIdx.z); }}
    __device__ static void init(unsigned long long (&bar)[slots]) {{
        if (leader()) {{
            for (int i=0; i<slots; ++i)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(addr(bar+i)) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }}
        __syncthreads();
    }}
    __device__ static void issue(unsigned epoch, void* tile, unsigned long long (&bar)[slots],
                                 const void* map, int x, int y) {{
        unsigned slot = epoch % slots, barrier = addr(bar+slot);
        if (leader()) {{
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(barrier), "r"(tx_bytes) : "memory");
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%0], [%1, {{%2, %3}}], [%4];" :: "r"(addr(tile)+slot*tx_bytes),
                         "l"(map), "r"(x), "r"(y), "r"(barrier) : "memory");
        }}
    }}
    __device__ static void wait(unsigned epoch, unsigned long long (&bar)[slots]) {{
        unsigned done;
        do {{
            asm volatile("{{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                         "selp.u32 %0, 1, 0, p; }}" : "=r"(done) : "r"(addr(bar+epoch%slots)),
                         "r"((epoch/slots)&1u) : "memory");
        }} while (!done);
    }}
    __device__ static void release() {{ __syncthreads(); }}
}};
"""


def lower_tma(plan, body):
    out = []
    for key, buf in plan["buffers"].items():
        if buf["copy"] != "tma" or f"KH_TMA_{key}::" not in body:
            continue
        n = buf["completion"]["expected_tx_bytes"]
        if n != buf["bytes_per_slot"] or n % 128:
            raise ValueError(f"{key}: contiguous TMA slots require matching, 128-byte aligned transfer extents")
        calls = re.findall(rf"KH_TMA_{key}::(init|issue|wait|release)\(([^;]*)\);", body)
        if [c[0] for c in calls] != ["init", "issue", "wait", "release"]:
            raise ValueError(f"{key}: expected init, issue, wait, release in the canonical single-cycle body")
        init, issue, wait, _ = [[a.strip() for a in args.split(",")] for _, args in calls]
        if len(issue) != 6 or len(wait) != 2 or init != [wait[1]] or issue[0] != wait[0] or issue[2] != wait[1]:
            raise ValueError(f"{key}: barrier or epoch differs between issue and wait")
        out.append(helpers(key, buf["slots"], n))
    return out
