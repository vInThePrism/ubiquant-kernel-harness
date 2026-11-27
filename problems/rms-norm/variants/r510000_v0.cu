// Variant 1 follows the RMSNormKernel structure of flashinfer
// (flashinfer-ai/flashinfer include/flashinfer/norm.cuh), Apache-2.0:
//   Licensed under the Apache License, Version 2.0; you may not use this file except
//   in compliance with the License. http://www.apache.org/licenses/LICENSE-2.0
#include <cuda_runtime.h>

#include <cstddef>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpsPerCta1024 = 1; // swept 1,2,4,8 -> 1
constexpr int kThreads4096 = 128; // swept 128,256,512,1024 -> 128
constexpr float kEpsilon = 1.0e-5f;
constexpr int kVariant = 0; // swept 0,1,2 -> 1
constexpr int kThreadsTwoPass8192 = 256; // swept 128,256,512,1024 -> 256
constexpr int kThreadsPersist8192 = 256; // swept 256,512 -> 256
constexpr int kCtasPerSmPersist8192 = 4; // swept 2,4,8 -> 4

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

// flashinfer-style: one CTA per row, low-register two-pass (sum pass, then re-read from L2).
template <int N, int THREADS>
__global__ void __launch_bounds__(THREADS)
rms_norm_two_pass_kernel(const float* __restrict__ X, float* __restrict__ Y, size_t B) {
    const size_t row = blockIdx.x;
    if (row >= B)
        return;
    constexpr int kRounds = N / (4 * THREADS);
    static_assert(kRounds >= 1 && N % (4 * THREADS) == 0, "bad thread count");
    const float4* row_input = reinterpret_cast<const float4*>(X + row * N);
    float4* row_output = reinterpret_cast<float4*>(Y + row * N);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < kRounds; ++i) {
        const float4 v = row_input[threadIdx.x + i * THREADS];
        sum = fmaf(v.x, v.x, sum);
        sum = fmaf(v.y, v.y, sum);
        sum = fmaf(v.z, v.z, sum);
        sum = fmaf(v.w, v.w, sum);
    }
    __shared__ float warp_sums[THREADS / 32];
    const float total = block_sum<THREADS>(sum, warp_sums);
    const float scale = rsqrtf(total * (1.0f / static_cast<float>(N)) + kEpsilon);
    #pragma unroll
    for (int i = 0; i < kRounds; ++i) {
        float4 v = row_input[threadIdx.x + i * THREADS];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        row_output[threadIdx.x + i * THREADS] = v;
    }
}

// Persistent CTAs, grid-stride over rows; the next row's loads are issued before the
// current row's reduction/store so HBM reads overlap the barrier and the write-out.
template <int N, int THREADS>
__global__ void __launch_bounds__(THREADS)
rms_norm_persist_kernel(const float* __restrict__ X, float* __restrict__ Y, size_t B) {
    constexpr int kVec = N / (4 * THREADS);
    constexpr int kWarps = THREADS / 32;
    static_assert(kVec >= 1 && N % (4 * THREADS) == 0, "bad thread count");
    __shared__ float warp_sums[2][kWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    size_t row = blockIdx.x;
    if (row >= B)
        return;
    float4 cur[kVec];
    {
        const float4* in = reinterpret_cast<const float4*>(X + row * N);
        #pragma unroll
        for (int i = 0; i < kVec; ++i)
            cur[i] = in[threadIdx.x + i * THREADS];
    }
    int parity = 0;
    while (true) {
        const size_t next = row + gridDim.x;
        const bool has_next = next < B;
        float4 nxt[kVec];
        if (has_next) {
            const float4* in = reinterpret_cast<const float4*>(X + next * N);
            #pragma unroll
            for (int i = 0; i < kVec; ++i)
                nxt[i] = in[threadIdx.x + i * THREADS];
        }
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < kVec; ++i) {
            sum = fmaf(cur[i].x, cur[i].x, sum);
            sum = fmaf(cur[i].y, cur[i].y, sum);
            sum = fmaf(cur[i].z, cur[i].z, sum);
            sum = fmaf(cur[i].w, cur[i].w, sum);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        if (lane == 0)
            warp_sums[parity][warp] = sum;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w)
            total += warp_sums[parity][w];
        parity ^= 1;
        const float scale = rsqrtf(total * (1.0f / static_cast<float>(N)) + kEpsilon);
        float4* out = reinterpret_cast<float4*>(Y + row * N);
        #pragma unroll
        for (int i = 0; i < kVec; ++i) {
            float4 v = cur[i];
            v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
            out[threadIdx.x + i * THREADS] = v;
        }
        if (!has_next)
            break;
        #pragma unroll
        for (int i = 0; i < kVec; ++i)
            cur[i] = nxt[i];
        row = next;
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
        rms_norm_row_kernel<4096, kThreads4096><<<static_cast<unsigned>(B), kThreads4096>>>(X, Y, B);
    } else if (N == 8192) {
        if constexpr (kVariant == 0) {
            rms_norm_row_kernel<8192, kThreads><<<static_cast<unsigned>(B), kThreads>>>(X, Y, B);
        } else if constexpr (kVariant == 1) {
            rms_norm_two_pass_kernel<8192, kThreadsTwoPass8192>
                <<<static_cast<unsigned>(B), kThreadsTwoPass8192>>>(X, Y, B);
        } else {
            static int sm_count = 0;
            if (sm_count == 0) {
                int dev = 0;
                cudaGetDevice(&dev);
                cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
                if (sm_count <= 0)
                    sm_count = 1;
            }
            size_t grid = static_cast<size_t>(sm_count) * kCtasPerSmPersist8192;
            if (grid > B)
                grid = B;
            rms_norm_persist_kernel<8192, kThreadsPersist8192>
                <<<static_cast<unsigned>(grid), kThreadsPersist8192>>>(X, Y, B);
        }
    } else if (N == 16384) {
        rms_norm_row_kernel<16384, kThreads><<<static_cast<unsigned>(B), kThreads>>>(X, Y, B);
    } else {
        rms_norm_generic_kernel<<<static_cast<unsigned>(B), kThreads>>>(X, Y, B, N);
    }
}
