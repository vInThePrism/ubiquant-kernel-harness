// @schedule
// {
//   "version": 1,
//   "algorithm": {"family": "fused-gemm-bias-relu", "partition": "one CTA per output tile", "inputs": ["A", "W", "bias"], "steps": [{"op": "contract", "reads": ["A", "W"], "result": "acc", "intrinsic": "fma_rn"}, {"op": "map", "reads": ["acc", "bias"], "result": "biased", "intrinsic": "add_rn"}, {"op": "map", "reads": ["biased"], "result": "out", "intrinsic": "relu"}], "outputs": ["out"]},
//   "tile": [64, 64, 16],
//   "block": [16, 16, 1],
//   "roles": {"workers": 8},
//   "buffers": {"A": {"slots": 1, "bytes_per_slot": 4352, "copy": "sync", "writer": "workers", "readers": ["workers"]}, "W": {"slots": 1, "bytes_per_slot": 4352, "copy": "sync", "writer": "workers", "readers": ["workers"]}},
//   "edges": [{"buffer": "A", "kind": "ready", "src": "workers", "dst": "workers", "scope": "cta"}, {"buffer": "A", "kind": "reuse", "src": "workers", "dst": "workers", "scope": "cta"}, {"buffer": "W", "kind": "ready", "src": "workers", "dst": "workers", "scope": "cta"}, {"buffer": "W", "kind": "reuse", "src": "workers", "dst": "workers", "scope": "cta"}]
// }
// @parameters
constexpr int KH_TILE_M = 64;
constexpr int KH_TILE_N = 64;
constexpr int KH_TILE_K = 16;
constexpr int KH_BLOCK_X = 16;
constexpr int KH_BLOCK_Y = 16;
constexpr int KH_BLOCK_Z = 1;
constexpr int KH_SLOTS_A = 1;
constexpr int KH_BYTES_A = 4352;
constexpr int KH_SLOTS_W = 1;
constexpr int KH_BYTES_W = 4352;
#define KH_OP_acc(x,y,acc) __fmaf_rn((x),(y),(acc))
#define KH_OP_biased(x,y) __fadd_rn((x),(y))
#define KH_OP_out(x) fmaxf((x),0.f)
#define KH_READY() __syncthreads()
#define KH_REUSE() __syncthreads()
// @end-schedule

// 种子解：正确优先的 fp32 分块 GEMM（CUDA core FMA），供 agent 迭代。
// C[B,M] = relu(A[B,N] @ W[M,N]^T + b[M])，全部 fp32 行主序。
#include <cuda_runtime.h>

// @cta-cycle A As
// @cta-cycle W Ws
namespace {
constexpr int TM = KH_TILE_M, TN = KH_TILE_N, TK = KH_TILE_K;  // block tile
constexpr int RM = TM / KH_BLOCK_Y, RN = TN / KH_BLOCK_X;             // 每线程 4x4，16x16 线程

static_assert(TM % KH_BLOCK_Y == 0 && TN % KH_BLOCK_X == 0 && KH_BLOCK_Z == 1);
static_assert(TM == TN, "cooperative load uses equal A/W tile widths");

__global__ void gemm_bias_relu(const float* __restrict__ A, const float* __restrict__ W,
                               const float* __restrict__ bias, float* __restrict__ C,
                               int B, int N, int M) {
    __shared__ float As[TK][TM + 4];
    __shared__ float Ws[TK][TN + 4];
    static_assert(KH_SLOTS_A == 1 && KH_SLOTS_W == 1, "single-buffer seed");
    static_assert(sizeof(As) == KH_BYTES_A && sizeof(Ws) == KH_BYTES_W, "shared layout differs from schedule");
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * KH_BLOCK_X + tx;
    const int row0 = blockIdx.y * TM, col0 = blockIdx.x * TN;
    float acc[RM][RN] = {};
    for (int k0 = 0; k0 < N; k0 += TK) {
        for (int i = tid; i < TM * TK; i += KH_BLOCK_X * KH_BLOCK_Y) {  // 转置装入 smem：As[k][m]
            int m = i / TK, k = i % TK;
            int gr = row0 + m, gk = k0 + k;
            As[k][m] = (gr < B && gk < N) ? A[(size_t)gr * N + gk] : 0.f;
            int gc = col0 + m;
            Ws[k][m] = (gc < M && gk < N) ? W[(size_t)gc * N + gk] : 0.f;
        }
        KH_READY();
#pragma unroll
        for (int k = 0; k < TK; ++k) {
            float a[RM], w[RN];
#pragma unroll
            for (int i = 0; i < RM; ++i) a[i] = As[k][ty * RM + i];
#pragma unroll
            for (int j = 0; j < RN; ++j) w[j] = Ws[k][tx * RN + j];
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) acc[i][j] = KH_OP_acc(a[i], w[j], acc[i][j]);
        }
        KH_REUSE();
    }
#pragma unroll
    for (int i = 0; i < RM; ++i) {
        int r = row0 + ty * RM + i;
        if (r >= B) continue;
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            int c = col0 + tx * RN + j;
            // @region epilogue
            if (c < M) C[(size_t)r * M + c] = KH_OP_out(KH_OP_biased(acc[i][j], bias[c]));
            // @end-region epilogue
        }
    }
}
}  // namespace

// Note: A, W, b, C are device pointers
extern "C" void solution(const float* A, const float* W, const float* b, float* C, size_t B, size_t N, size_t M) {
    dim3 block(KH_BLOCK_X, KH_BLOCK_Y), grid((unsigned)((M + TN - 1) / TN), (unsigned)((B + TM - 1) / TM));
    gemm_bias_relu<<<grid, block>>>(A, W, b, C, (int)B, (int)N, (int)M);
}
