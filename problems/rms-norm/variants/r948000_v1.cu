// Shared-cache path adapted from Oneflow-Inc/oneflow rms_norm.cuh
// (Apache License, Version 2.0).
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include <cuda_runtime.h>

#include <cstddef>

namespace {

constexpr int kVariant = 1; // swept 0,1,2,3,4,5,6,7 -> 0
constexpr int kRereadCs = 0; // swept 0,1 -> 0
constexpr int kCacheThreads = 256;
constexpr int kThreads = 256;
constexpr int kWarpsPerCta1024 = 1; // swept 1,2,4,8 -> 1
constexpr int kRowThreads4096 = 128; // swept 32,64,128 -> 128
constexpr int kRowsPerCta4096 = 1; // swept 1,2,4,8 -> 1
constexpr float kEpsilon = 1.0e-5f;

template <int THREADS>
__device__ __forceinline__ float block_sum(float value, float* warp_sums) {
    constexpr int kBlockWarps = THREADS / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, offset);

    if (lane == 0)
        warp_sums[warp] = value;
    __syncthreads();

    if (warp == 0) {
        value = lane < kBlockWarps ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, offset);
        if (lane == 0)
            warp_sums[0] = value;
    }
    __syncthreads();
    return warp_sums[0];
}

// One warp per row, WARPS independent rows per CTA: no shared memory, no barriers.
template <int N, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
rms_norm_warp_row_kernel(const float* __restrict__ X, float* __restrict__ Y, size_t B) {
    const int lane = threadIdx.x & 31;
    const size_t row = static_cast<size_t>(blockIdx.x) * WARPS + (threadIdx.x >> 5);
    if (row >= B)
        return;

    constexpr int kVectorsPerLane = N / (4 * 32);
    const float4* row_input = reinterpret_cast<const float4*>(X + row * N);
    float4* row_output = reinterpret_cast<float4*>(Y + row * N);
    float4 values[kVectorsPerLane];
    float sum = 0.0f;

    #pragma unroll
    for (int i = 0; i < kVectorsPerLane; ++i) {
        const float4 value = row_input[lane + i * 32];
        values[i] = value;
        sum = fmaf(value.x, value.x, sum);
        sum = fmaf(value.y, value.y, sum);
        sum = fmaf(value.z, value.z, sum);
        sum = fmaf(value.w, value.w, sum);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);

    const float scale = rsqrtf(sum * (1.0f / static_cast<float>(N)) + kEpsilon);

    #pragma unroll
    for (int i = 0; i < kVectorsPerLane; ++i) {
        float4 value = values[i];
        value.x *= scale;
        value.y *= scale;
        value.z *= scale;
        value.w *= scale;
        row_output[lane + i * 32] = value;
    }
}

template <int N, int THREADS>
__global__ void __launch_bounds__(THREADS)
rms_norm_row_kernel(const float* __restrict__ X,
                    float* __restrict__ Y,
                    size_t B) {
    const size_t row = blockIdx.x;
    if (row >= B)
        return;

    constexpr int kVectorsPerThread = N / (4 * THREADS);
    static_assert(kVectorsPerThread >= 1 && N % (4 * THREADS) == 0, "bad thread count");
    const int thread = threadIdx.x;
    const float4* row_input = reinterpret_cast<const float4*>(X + row * N);
    float4* row_output = reinterpret_cast<float4*>(Y + row * N);
    float4 values[kVectorsPerThread];
    float sum = 0.0f;

    #pragma unroll
    for (int i = 0; i < kVectorsPerThread; ++i) {
        const float4 value = row_input[thread + i * THREADS];
        values[i] = value;
        sum = fmaf(value.x, value.x, sum);
        sum = fmaf(value.y, value.y, sum);
        sum = fmaf(value.z, value.z, sum);
        sum = fmaf(value.w, value.w, sum);
    }

    __shared__ float warp_sums[THREADS / 32];
    const float sum_of_squares = block_sum<THREADS>(sum, warp_sums);
    const float scale = rsqrtf(sum_of_squares * (1.0f / static_cast<float>(N)) + kEpsilon);

    #pragma unroll
    for (int i = 0; i < kVectorsPerThread; ++i) {
        float4 value = values[i];
        value.x *= scale;
        value.y *= scale;
        value.z *= scale;
        value.w *= scale;
        row_output[thread + i * THREADS] = value;
    }
}

// Independent row groups retain each input vector until the row scale is ready.
// Replicated warp reduction removes the second CTA barrier for multiwarp groups.
template <int ROW_THREADS, int ROWS>
__global__ void __launch_bounds__(ROW_THREADS * ROWS)
rms_norm_grouped4096_kernel(const float* __restrict__ X,
                            float* __restrict__ Y, size_t B) {
    constexpr int kN = 4096;
    constexpr int kWarpsPerRow = ROW_THREADS / 32;
    constexpr int kVectors = kN / (4 * ROW_THREADS);
    const int group = threadIdx.x / ROW_THREADS;
    const int thread = threadIdx.x % ROW_THREADS;
    const int lane = thread & 31;
    const int warp = thread / 32;
    const size_t row = static_cast<size_t>(blockIdx.x) * ROWS + group;
    const bool valid = row < B;
    float4 values[kVectors];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < kVectors; ++i) {
        float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid)
            value = reinterpret_cast<const float4*>(X + row * kN)[thread + i * ROW_THREADS];
        values[i] = value;
        sum = fmaf(value.x, value.x, sum);
        sum = fmaf(value.y, value.y, sum);
        sum = fmaf(value.z, value.z, sum);
        sum = fmaf(value.w, value.w, sum);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    if constexpr (kWarpsPerRow > 1) {
        __shared__ float partial[ROWS][kWarpsPerRow];
        if (lane == 0)
            partial[group][warp] = sum;
        __syncthreads();
        // Every warp computes its row total; storage is never reused.
        sum = lane < kWarpsPerRow ? partial[group][lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    const float scale = rsqrtf(sum * (1.0f / static_cast<float>(kN)) + kEpsilon);
    #pragma unroll
    for (int i = 0; i < kVectors; ++i) {
        float4 value = values[i];
        value.x *= scale;
        value.y *= scale;
        value.z *= scale;
        value.w *= scale;
        if (valid)
            reinterpret_cast<float4*>(Y + row * kN)[thread + i * ROW_THREADS] = value;
    }
}

// OneFlow-style shared cache for N=16384, split three ways per thread:
// SHARED iterations cached in shared memory, REGS iterations retained in
// registers, the remaining iterations re-read from global (just read by this
// CTA, so L2-resident). Smaller per-CTA residency lets more CTAs fit per SM
// (512 rows need >= 7 CTAs/SM on 78 SMs for a single wave).
template <int THREADS, int SHARED, int REGS, int MINB, bool REREAD_CS>
__global__ void __launch_bounds__(THREADS, MINB)
rms_norm_split_cache_kernel(const float* __restrict__ X,
                            float* __restrict__ Y) {
    constexpr int N = 16384;
    constexpr int WARPS = THREADS / 32;
    constexpr int ITERS = N / (4 * THREADS);
    static_assert(N % (4 * THREADS) == 0, "bad thread count");
    static_assert(SHARED + REGS <= ITERS, "bad cache partition");
    extern __shared__ __align__(16) unsigned char cache_bytes[];
    float4* cache = reinterpret_cast<float4*>(cache_bytes);
    const size_t row = blockIdx.x;
    const float4* input = reinterpret_cast<const float4*>(X + row * N);
    float4* output = reinterpret_cast<float4*>(Y + row * N);
    float4 retained[REGS > 0 ? REGS : 1];
    float sum = 0.0f;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int i = threadIdx.x + it * THREADS;
        const float4 v = input[i];
        if (it < SHARED)
            cache[i] = v;
        else if (it < SHARED + REGS)
            retained[it - SHARED] = v;
        sum = fmaf(v.x, v.x, sum);
        sum = fmaf(v.y, v.y, sum);
        sum = fmaf(v.z, v.z, sum);
        sum = fmaf(v.w, v.w, sum);
    }
    __shared__ float partial[WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    if (lane == 0)
        partial[warp] = sum;
    __syncthreads();
    // Every warp reconstructs the total; storage is never reused.
    sum = lane < WARPS ? partial[lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    const float scale = rsqrtf(sum * (1.0f / N) + kEpsilon);
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int i = threadIdx.x + it * THREADS;
        float4 v;
        if (it < SHARED)
            v = cache[i];
        else if (it < SHARED + REGS)
            v = retained[it - SHARED];
        else
            v = REREAD_CS ? __ldcs(input + i) : __ldg(input + i);
        v.x *= scale;
        v.y *= scale;
        v.z *= scale;
        v.w *= scale;
        output[i] = v;
    }
}

template <int V>
void launch_split16384(const float* X, float* Y, size_t B) {
    // Per variant (256 threads -> 16 float4 iterations per thread):
    // shared iterations, register iterations, min CTAs/SM; rest re-read.
    constexpr int kShared[8] = {8, 9, 7, 6, 4, 8, 5, 7};
    constexpr int kRegs[8] = {8, 7, 4, 4, 4, 4, 3, 3};
    constexpr int kMinBlocks[8] = {1, 6, 7, 8, 8, 6, 8, 7};
    constexpr int S = kShared[V];
    constexpr int R = kRegs[V];
    constexpr int M = kMinBlocks[V];
    constexpr size_t smem = static_cast<size_t>(S) * kCacheThreads * sizeof(float4);
    auto kernel = rms_norm_split_cache_kernel<kCacheThreads, S, R, M, (kRereadCs != 0)>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    kernel<<<static_cast<unsigned>(B), kCacheThreads, smem>>>(X, Y);
}

__global__ void rms_norm_generic_kernel(const float* __restrict__ X,
                                       float* __restrict__ Y,
                                       size_t B,
                                       size_t N) {
    const size_t row = blockIdx.x;
    if (row >= B)
        return;

    const float* row_input = X + row * N;
    float* row_output = Y + row * N;
    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < N; i += blockDim.x)
        sum = fmaf(row_input[i], row_input[i], sum);

    __shared__ float warp_sums[kThreads / 32];
    const float sum_of_squares = block_sum<kThreads>(sum, warp_sums);
    const float scale = rsqrtf(sum_of_squares * (1.0f / static_cast<float>(N)) + kEpsilon);
    for (size_t i = threadIdx.x; i < N; i += blockDim.x)
        row_output[i] = row_input[i] * scale;
}

}

extern "C" void solution(const float* X, float* Y, size_t B, size_t N) {
    if (N == 1024) {
        const unsigned grid = static_cast<unsigned>((B + kWarpsPerCta1024 - 1) / kWarpsPerCta1024);
        rms_norm_warp_row_kernel<1024, kWarpsPerCta1024><<<grid, kWarpsPerCta1024 * 32>>>(X, Y, B);
    } else if (N == 4096) {
        const unsigned grid = static_cast<unsigned>((B + kRowsPerCta4096 - 1) / kRowsPerCta4096);
        rms_norm_grouped4096_kernel<kRowThreads4096, kRowsPerCta4096>
            <<<grid, kRowThreads4096 * kRowsPerCta4096>>>(X, Y, B);
    } else if (N == 8192) {
        rms_norm_row_kernel<8192, kThreads><<<static_cast<unsigned>(B), kThreads>>>(X, Y, B);
    } else if (N == 16384) {
        launch_split16384<kVariant>(X, Y, B);
    } else {
        rms_norm_generic_kernel<<<static_cast<unsigned>(B), kThreads>>>(X, Y, B, N);
    }
}
