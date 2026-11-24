// @schedule
// {
//   "version": 2,
//   "algorithm": {"family": "fused-gemm-bias-relu", "partition": "one CTA per 64x64 output tile; TMA producer warp feeds 8 FMA warps", "inputs": ["A", "W", "bias"], "steps": [{"op": "contract", "reads": ["A", "W"], "result": "acc", "intrinsic": "fma_rn"}, {"op": "map", "reads": ["acc", "bias"], "result": "biased", "intrinsic": "add_rn"}, {"op": "map", "reads": ["biased"], "result": "out", "intrinsic": "relu"}], "outputs": ["out"]},
//   "tile": [64, 64, 32],
//   "block": [288, 1, 1],
//   "roles": {"load": {"warps": 1}, "math": {"warps": 8}},
//   "ctas_per_sm": 1,
//   "buffers": {},
//   "edges": [],
//   "pipelines": {"ab": {"stages": 3, "producer": "load", "consumer": "math", "copy": "tma", "buffers": {"A": 8192, "W": 8192}}}
// }
// @parameters
[[maybe_unused]] constexpr int KH_TILE_M = 64;
[[maybe_unused]] constexpr int KH_TILE_N = 64;
[[maybe_unused]] constexpr int KH_TILE_K = 32;
[[maybe_unused]] constexpr int KH_BLOCK_X = 288;
[[maybe_unused]] constexpr int KH_BLOCK_Y = 1;
[[maybe_unused]] constexpr int KH_BLOCK_Z = 1;
[[maybe_unused]] constexpr int KH_STAGES_AB = 3;
[[maybe_unused]] constexpr int KH_SMEM_AB = 51200;
[[maybe_unused]] constexpr int KH_THREADS = 288;
[[maybe_unused]] constexpr int KH_CTAS_PER_SM = 1;
[[maybe_unused]] constexpr int KH_REG_BASELINE = 168;
#define KH_LAUNCH_BOUNDS __launch_bounds__(288, 1)
__device__ __forceinline__ unsigned kh_linear_tid() { return threadIdx.x + 288u * (threadIdx.y + 1u * threadIdx.z); }
__device__ __forceinline__ unsigned kh_warp_id() { return __shfl_sync(0xffffffffu, kh_linear_tid() >> 5, 0); }
__device__ __forceinline__ unsigned kh_lane_id() { return kh_linear_tid() & 31u; }
[[maybe_unused]] constexpr int KH_ROLE_LOAD_WARP0 = 0;
[[maybe_unused]] constexpr int KH_ROLE_LOAD_WARPS = 1;
__device__ __forceinline__ bool kh_role_load() { return kh_warp_id() - 0u < 1u; }
__device__ __forceinline__ unsigned kh_role_load_tid() { return kh_linear_tid() - 0u; }
[[maybe_unused]] constexpr int KH_ROLE_MATH_WARP0 = 1;
[[maybe_unused]] constexpr int KH_ROLE_MATH_WARPS = 8;
__device__ __forceinline__ bool kh_role_math() { return kh_warp_id() - 1u < 8u; }
__device__ __forceinline__ unsigned kh_role_math_tid() { return kh_linear_tid() - 32u; }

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

// ---- pipeline ab: 3 stages, load -> math, tma ----
struct KH_PIPE_ab {
    static constexpr unsigned stages = 3;
    static constexpr unsigned tx_bytes = 16384;
    static constexpr unsigned full_arrivals = 1;
    static constexpr unsigned empty_arrivals = 8;  // one per math warp
    struct Storage {
        alignas(1024) unsigned char A[3][8192];
        alignas(1024) unsigned char W[3][8192];
        alignas(8) unsigned long long full[3];
        alignas(8) unsigned long long empty[3];
    };
    static constexpr int smem_bytes = (int)sizeof(Storage) + 1024;  // dynamic smem incl. realignment slack
    __device__ static Storage& storage(void* raw) {
        return *reinterpret_cast<Storage*>((reinterpret_cast<unsigned long long>(raw) + 1023ull) & ~1023ull);
    }
    __device__ static unsigned stage(unsigned it) { return it % stages; }
    __device__ static unsigned phase(unsigned it) { return (it / stages) & 1u; }
    __device__ static unsigned char* A(Storage& s, unsigned it) { return s.A[it % stages]; }
    static constexpr unsigned bytes_A = 8192;
    __device__ static unsigned char* W(Storage& s, unsigned it) { return s.W[it % stages]; }
    static constexpr unsigned bytes_W = 8192;
    __device__ static unsigned sa(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
    __device__ static void wait_parity(unsigned long long* bar, unsigned parity) {
        unsigned done;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                         : "=r"(done) : "r"(sa(bar)), "r"(parity) : "memory");
        } while (!done);
    }
    // ALL threads of the CTA, once, before any role branches.
    __device__ static void init(Storage& s) {
        if (kh_linear_tid() == 0) {
            for (unsigned i = 0; i < stages; ++i) {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(&s.full[i])), "r"(full_arrivals) : "memory");
                asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(&s.empty[i])), "r"(empty_arrivals) : "memory");
            }
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
    }
    // Producer, ONE elected thread: wait until consumers freed this slot, then arm full[] for tx_bytes.
    __device__ static void producer_acquire(Storage& s, unsigned it) {
        unsigned st = it % stages;
        wait_parity(&s.empty[st], ((it / stages) & 1u) ^ 1u);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(&s.full[st])), "r"(tx_bytes) : "memory");
    }
    __device__ static void producer_commit(Storage&, unsigned) {}  // TMA completes the phase via complete_tx
    __device__ static void load_A(Storage& s, unsigned it, const void* map, unsigned byte_offset, int c0) {
        unsigned st = it % stages;
        asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2}], [%3];"
                     :: "r"(sa(s.A[st]) + byte_offset), "l"(map), "r"(c0), "r"(sa(&s.full[st])) : "memory");
    }
    __device__ static void load_A(Storage& s, unsigned it, const void* map, unsigned byte_offset, int c0, int c1) {
        unsigned st = it % stages;
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3}], [%4];"
                     :: "r"(sa(s.A[st]) + byte_offset), "l"(map), "r"(c0), "r"(c1), "r"(sa(&s.full[st])) : "memory");
    }
    __device__ static void load_A(Storage& s, unsigned it, const void* map, unsigned byte_offset, int c0, int c1, int c2) {
        unsigned st = it % stages;
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3, %4}], [%5];"
                     :: "r"(sa(s.A[st]) + byte_offset), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(sa(&s.full[st])) : "memory");
    }
    __device__ static void load_A(Storage& s, unsigned it, const void* map, unsigned byte_offset, int c0, int c1, int c2, int c3) {
        unsigned st = it % stages;
        asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3, %4, %5}], [%6];"
                     :: "r"(sa(s.A[st]) + byte_offset), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(sa(&s.full[st])) : "memory");
    }
    __device__ static void load_A(Storage& s, unsigned it, const void* map, unsigned byte_offset, int c0, int c1, int c2, int c3, int c4) {
        unsigned st = it % stages;
        asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                     :: "r"(sa(s.A[st]) + byte_offset), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(sa(&s.full[st])) : "memory");
    }
    __device__ static void load_W(Storage& s, unsigned it, const void* map, unsigned byte_offset, int c0) {
        unsigned st = it % stages;
        asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2}], [%3];"
                     :: "r"(sa(s.W[st]) + byte_offset), "l"(map), "r"(c0), "r"(sa(&s.full[st])) : "memory");
    }
    __device__ static void load_W(Storage& s, unsigned it, const void* map, unsigned byte_offset, int c0, int c1) {
        unsigned st = it % stages;
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3}], [%4];"
                     :: "r"(sa(s.W[st]) + byte_offset), "l"(map), "r"(c0), "r"(c1), "r"(sa(&s.full[st])) : "memory");
    }
    __device__ static void load_W(Storage& s, unsigned it, const void* map, unsigned byte_offset, int c0, int c1, int c2) {
        unsigned st = it % stages;
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3, %4}], [%5];"
                     :: "r"(sa(s.W[st]) + byte_offset), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(sa(&s.full[st])) : "memory");
    }
    __device__ static void load_W(Storage& s, unsigned it, const void* map, unsigned byte_offset, int c0, int c1, int c2, int c3) {
        unsigned st = it % stages;
        asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3, %4, %5}], [%6];"
                     :: "r"(sa(s.W[st]) + byte_offset), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(sa(&s.full[st])) : "memory");
    }
    __device__ static void load_W(Storage& s, unsigned it, const void* map, unsigned byte_offset, int c0, int c1, int c2, int c3, int c4) {
        unsigned st = it % stages;
        asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                     :: "r"(sa(s.W[st]) + byte_offset), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(sa(&s.full[st])) : "memory");
    }
    // Consumer, ALL math threads: block until stage `it` has landed.
    __device__ static void consumer_wait(Storage& s, unsigned it) { wait_parity(&s.full[it % stages], (it / stages) & 1u); }
    // Consumer, ALL math threads, after their LAST read of stage `it` (wgmma: after wgmma.wait_group).
    __device__ static void consumer_release(Storage& s, unsigned it) {
        __syncwarp();
        if (kh_lane_id() == 0)
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(&s.empty[it % stages])) : "memory");
    }
};
#define KH_OP_acc(x,y,acc) __fmaf_rn((x),(y),(acc))
#define KH_OP_biased(x,y) __fadd_rn((x),(y))
#define KH_OP_out(x) fmaxf((x),0.f)
// @end-schedule

// 种子解（schedule v2 示例）：fp32 GEMM + bias + ReLU，3-stage TMA 流水线。
// warp 0 = load：一个线程按 it 顺序 producer_acquire → load_A / load_W；
// warp 1..8 = math：consumer_wait → 从 128B swizzle 的 smem 读 float4 做 FMA → consumer_release。
// full/empty mbarrier、stage 下标与 phase 位全部由 schedule 生成（KH_PIPE_ab），源码里不写 mbarrier PTX。
// C[B,M] = relu(A[B,N] @ W[M,N]^T + b[M])，fp32 行主序。TMA 要求 N % 4 == 0 且指针 16B 对齐，否则走回退 kernel。
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int TM = KH_TILE_M, TN = KH_TILE_N, TK = KH_TILE_K;
using Pipe = KH_PIPE_ab;
static_assert(TK * 4 == 128, "SWIZZLE_128B: each tile row is exactly 128 bytes");
static_assert(Pipe::bytes_A == TM * TK * 4 && Pipe::bytes_W == TN * TK * 4, "TMA box differs from schedule");
static_assert(KH_ROLE_MATH_WARPS * 32 == (TM / 4) * (TN / 4), "one math thread per 4x4 outputs");

// Row r, float4 chunk k4 of a [rows][32 floats] tile written by TMA with 128-byte swizzle:
// the 16-byte chunk index is XOR-ed with (r % 8), so 8 threads reading 8 rows hit 8 different bank groups.
__device__ __forceinline__ float4 lds_swizzled(const unsigned char* tile, int r, int k4) {
    return *reinterpret_cast<const float4*>(tile + r * 128 + ((k4 ^ (r & 7)) << 4));
}

__device__ __forceinline__ void fma4(float& acc, float4 a, float4 w) {
    acc = KH_OP_acc(a.x, w.x, acc);
    acc = KH_OP_acc(a.y, w.y, acc);
    acc = KH_OP_acc(a.z, w.z, acc);
    acc = KH_OP_acc(a.w, w.w, acc);
}

__global__ void KH_LAUNCH_BOUNDS gemm_bias_relu_tma(const __grid_constant__ CUtensorMap map_a,
                                                    const __grid_constant__ CUtensorMap map_w,
                                                    const float* __restrict__ bias, float* __restrict__ C,
                                                    int B, int N, int M) {
    extern __shared__ unsigned char smem_raw[];
    Pipe::Storage& s = Pipe::storage(smem_raw);
    Pipe::init(s);
    const int row0 = blockIdx.y * TM, col0 = blockIdx.x * TN;
    const unsigned k_tiles = (unsigned)((N + TK - 1) / TK);

    if (kh_role_load()) {
        if (kh_lane_id() == 0) {
            for (unsigned it = 0; it < k_tiles; ++it) {
                Pipe::producer_acquire(s, it);
                // Coordinates are innermost first: (k, row). Out-of-range rows/cols are zero-filled by TMA.
                Pipe::load_A(s, it, &map_a, 0, (int)(it * TK), row0);
                Pipe::load_W(s, it, &map_w, 0, (int)(it * TK), col0);
            }
        }
        return;
    }

    if (kh_role_math()) {
        const unsigned t = kh_role_math_tid();
        const int tx = (int)(t % 16), ty = (int)(t / 16);
        float acc[4][4] = {};
        for (unsigned it = 0; it < k_tiles; ++it) {
            Pipe::consumer_wait(s, it);
            const unsigned char* a = Pipe::A(s, it);
            const unsigned char* w = Pipe::W(s, it);
#pragma unroll
            for (int k4 = 0; k4 < TK / 4; ++k4) {
                float4 av[4], wv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) av[i] = lds_swizzled(a, ty + 16 * i, k4);
#pragma unroll
                for (int j = 0; j < 4; ++j) wv[j] = lds_swizzled(w, tx + 16 * j, k4);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) fma4(acc[i][j], av[i], wv[j]);
            }
            Pipe::consumer_release(s, it);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = row0 + ty + 16 * i;
            if (r >= B) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = col0 + tx + 16 * j;
                if (c < M) C[(size_t)r * M + c] = KH_OP_out(KH_OP_biased(acc[i][j], bias[c]));
            }
        }
    }
}

// Fallback for shapes TMA cannot describe (row stride not a multiple of 16 bytes, misaligned pointers).
__global__ void gemm_bias_relu_simple(const float* __restrict__ A, const float* __restrict__ W,
                                      const float* __restrict__ bias, float* __restrict__ C, int B, int N, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (c >= M || r >= B) return;
    float acc = 0.f;
    for (int k = 0; k < N; ++k) acc = KH_OP_acc(A[(size_t)r * N + k], W[(size_t)c * N + k], acc);
    C[(size_t)r * M + c] = KH_OP_out(KH_OP_biased(acc, bias[c]));
}

bool make_map(CUtensorMap* map, const float* base, size_t inner, size_t outer, unsigned box_outer) {
    cuuint64_t dims[2] = {inner, outer}, strides[1] = {inner * sizeof(float)};
    cuuint32_t box[2] = {(cuuint32_t)TK, box_outer};
    return kh_encode_tensor_map(map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, base, dims, strides, box,
                                CU_TENSOR_MAP_SWIZZLE_128B);
}
}  // namespace

// Note: A, W, b, C are device pointers
extern "C" void solution(const float* A, const float* W, const float* b, float* C, size_t B, size_t N, size_t M) {
    if (B == 0 || M == 0) return;
    CUtensorMap map_a, map_w;
    const bool tma_ok = N % 4 == 0 && N > 0 && (((uintptr_t)A | (uintptr_t)W) % 16) == 0
        && make_map(&map_a, A, N, B, TM) && make_map(&map_w, W, N, M, TN)
        && cudaFuncSetAttribute(gemm_bias_relu_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, Pipe::smem_bytes) == cudaSuccess;
    if (!tma_ok) {
        dim3 grid((unsigned)((M + 127) / 128), (unsigned)B);
        gemm_bias_relu_simple<<<grid, 128>>>(A, W, b, C, (int)B, (int)N, (int)M);
        return;
    }
    dim3 grid((unsigned)((M + TN - 1) / TN), (unsigned)((B + TM - 1) / TM));
    gemm_bias_relu_tma<<<grid, KH_THREADS, Pipe::smem_bytes>>>(map_a, map_w, b, C, (int)B, (int)N, (int)M);
}
