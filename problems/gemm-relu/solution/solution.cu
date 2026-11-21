// 种子解：正确优先的 fp32 分块 GEMM（CUDA core FMA），供 agent 迭代。
// C[B,M] = relu(A[B,N] @ W[M,N]^T + b[M])，全部 fp32 行主序。
#include <cuda_runtime.h>

namespace {
constexpr int TM = 64, TN = 64, TK = 16;  // block tile
constexpr int RM = 4, RN = 4;             // 每线程 4x4，16x16 线程

__global__ void gemm_bias_relu(const float* __restrict__ A, const float* __restrict__ W,
                               const float* __restrict__ bias, float* __restrict__ C,
                               int B, int N, int M) {
    __shared__ float As[TK][TM + 4];
    __shared__ float Ws[TK][TN + 4];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    const int row0 = blockIdx.y * TM, col0 = blockIdx.x * TN;
    float acc[RM][RN] = {};
    for (int k0 = 0; k0 < N; k0 += TK) {
        for (int i = tid; i < TM * TK; i += 256) {  // 转置装入 smem：As[k][m]
            int m = i / TK, k = i % TK;
            int gr = row0 + m, gk = k0 + k;
            As[k][m] = (gr < B && gk < N) ? A[(size_t)gr * N + gk] : 0.f;
            int gc = col0 + m;
            Ws[k][m] = (gc < M && gk < N) ? W[(size_t)gc * N + gk] : 0.f;
        }
        __syncthreads();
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
                for (int j = 0; j < RN; ++j) acc[i][j] = fmaf(a[i], w[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RM; ++i) {
        int r = row0 + ty * RM + i;
        if (r >= B) continue;
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            int c = col0 + tx * RN + j;
            if (c < M) C[(size_t)r * M + c] = fmaxf(acc[i][j] + bias[c], 0.f);
        }
    }
}
}  // namespace

// Note: A, W, b, C are device pointers
extern "C" void solution(const float* A, const float* W, const float* b, float* C, size_t B, size_t N, size_t M) {
    dim3 block(16, 16), grid((unsigned)((M + TN - 1) / TN), (unsigned)((B + TM - 1) / TM));
    gemm_bias_relu<<<grid, block>>>(A, W, b, C, (int)B, (int)N, (int)M);
}
