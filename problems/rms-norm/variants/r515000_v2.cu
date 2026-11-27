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

constexpr int kVariant = 2; // swept 0,1,2 -> 0
constexpr int kCacheThreads = 256; // swept 128,256,512 -> 256
constexpr int kPackWidth = 4; // swept 1,2,4 -> 4
constexpr int kThreads = 256;
constexpr int kWarpsPerCta1024 = 1; // swept 1,2,4,8 -> 1
constexpr int kThreads4096 = 128; // swept 128,256,512,1024 -> 128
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

template <int PACK>
struct alignas(PACK * sizeof(float)) CachePack {
    float data[PACK];
};

// OneFlow's pack -> shared cache -> block reduction -> shared reload structure.
// COMBINED uses packed shared accesses and the existing grouped-row reduction:
// all warps reconstruct the total, removing the second CTA barrier.
template <int THREADS, int PACK, bool COMBINED>
__global__ void __launch_bounds__(THREADS)
rms_norm_oneflow_cache_kernel(const float* __restrict__ X,
                              float* __restrict__ Y) {
    constexpr int N = 16384;
    constexpr int WARPS = THREADS / 32;
    extern __shared__ __align__(16) unsigned char cache_bytes[];
    float* cache = reinterpret_cast<float*>(cache_bytes);
    CachePack<PACK>* packed_cache = reinterpret_cast<CachePack<PACK>*>(cache);
    const size_t row = blockIdx.x;
    const CachePack<PACK>* input = reinterpret_cast<const CachePack<PACK>*>(X + row * N);
    CachePack<PACK>* output = reinterpret_cast<CachePack<PACK>*>(Y + row * N);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < N / PACK; i += THREADS) {
        const CachePack<PACK> value = input[i];
        if constexpr (COMBINED)
            packed_cache[i] = value;
        #pragma unroll
        for (int j = 0; j < PACK; ++j) {
            if constexpr (!COMBINED)
                cache[i * PACK + j] = value.data[j];
            sum += value.data[j] * value.data[j];
        }
    }
    __shared__ float partial[WARPS];
    if constexpr (COMBINED) {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        if (lane == 0)
            partial[warp] = sum;
        __syncthreads();
        sum = lane < WARPS ? partial[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    } else {
        sum = block_sum<THREADS>(sum, partial);
    }
    const float scale = rsqrtf(sum * (1.0f / N) + kEpsilon);
    for (int i = threadIdx.x; i < N / PACK; i += THREADS) {
        CachePack<PACK> value;
        if constexpr (COMBINED)
            value = packed_cache[i];
        #pragma unroll
        for (int j = 0; j < PACK; ++j) {
            if constexpr (!COMBINED)
                value.data[j] = cache[i * PACK + j];
            value.data[j] *= scale;
        }
        output[i] = value;
    }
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
        if constexpr (kVariant == 0) {
            rms_norm_row_kernel<16384, kThreads><<<static_cast<unsigned>(B), kThreads>>>(X, Y, B);
        } else if constexpr (kVariant == 1) {
            cudaFuncSetAttribute(rms_norm_oneflow_cache_kernel<kCacheThreads, kPackWidth, false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, 16384 * sizeof(float));
            rms_norm_oneflow_cache_kernel<kCacheThreads, kPackWidth, false>
                <<<static_cast<unsigned>(B), kCacheThreads, 16384 * sizeof(float)>>>(X, Y);
        } else if constexpr (kVariant == 2) {
            cudaFuncSetAttribute(rms_norm_oneflow_cache_kernel<kCacheThreads, kPackWidth, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, 16384 * sizeof(float));
            rms_norm_oneflow_cache_kernel<kCacheThreads, kPackWidth, true>
                <<<static_cast<unsigned>(B), kCacheThreads, 16384 * sizeof(float)>>>(X, Y);
        }
    } else {
        rms_norm_generic_kernel<<<static_cast<unsigned>(B), kThreads>>>(X, Y, B, N);
    }
}
