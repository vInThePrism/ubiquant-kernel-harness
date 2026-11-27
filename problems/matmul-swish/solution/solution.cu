#include <cuda_runtime.h>
#include <math.h>

namespace {
constexpr int TM = 64;
constexpr int TN = 64;
constexpr int TK = 16;
constexpr int BX = 16;
constexpr int BY = 16;
constexpr int RM = TM / BY;
constexpr int RN = TN / BX;

// FP32 shared-memory tiled GEMM; each thread accumulates a 4 x 4 tile.
__global__ void matmul_swish(const float* input_matrix,
                             const float* weight_matrix,
                             const float* bias, float scaling_factor,
                             float* output, size_t batch_size,
                             size_t in_features, size_t out_features) {
    __shared__ float inputs[TK][TM + 4];
    __shared__ float weights[TK][TN + 4];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BX + tx;
    const size_t row0 = static_cast<size_t>(blockIdx.y) * TM;
    const size_t col0 = static_cast<size_t>(blockIdx.x) * TN;
    float acc[RM][RN] = {};

    for (size_t k0 = 0; k0 < in_features; k0 += TK) {
        for (int index = tid; index < TM * TK; index += BX * BY) {
            const int m = index / TK;
            const int k = index % TK;
            const size_t row = row0 + m;
            const size_t col = col0 + m;
            const size_t gk = k0 + k;
            inputs[k][m] = (row < batch_size && gk < in_features)
                ? input_matrix[row * in_features + gk] : 0.0f;
            weights[k][m] = (col < out_features && gk < in_features)
                ? weight_matrix[col * in_features + gk] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TK; ++k) {
            float a[RM], w[RN];
#pragma unroll
            for (int i = 0; i < RM; ++i) a[i] = inputs[k][ty * RM + i];
#pragma unroll
            for (int j = 0; j < RN; ++j) w[j] = weights[k][tx * RN + j];
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = __fmaf_rn(a[i], w[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const size_t row = row0 + ty * RM + i;
        if (row >= batch_size) continue;
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const size_t col = col0 + tx * RN + j;
            if (col < out_features) {
                const float z = __fadd_rn(acc[i][j], bias[col]);
                const float sigmoid = 1.0f / (1.0f + expf(-z));
                output[row * out_features + col] = scaling_factor * (z * sigmoid);
            }
        }
    }
}
}  // namespace

extern "C" void solution(const float* input_matrix, const float* weight_matrix, const float* bias, const float scaling_factor, float* output, size_t batch_size, size_t in_features, size_t out_features) {
    if (batch_size == 0 || out_features == 0) return;
    const dim3 block(BX, BY);
    const dim3 grid(static_cast<unsigned>((out_features + TN - 1) / TN),
                    static_cast<unsigned>((batch_size + TM - 1) / TM));
    matmul_swish<<<grid, block>>>(input_matrix, weight_matrix, bias, scaling_factor,
                                 output, batch_size, in_features, out_features);
}
