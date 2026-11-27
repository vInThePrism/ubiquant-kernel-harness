// CUTLASS CTA norm structure adapted from NVIDIA/cutlass cta_norm.py.
// Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
// Variant 0 reuses the flashinfer RMSNormKernel adaptation in r510000_v1.cu.
// Licensed under the Apache License, Version 2.0; you may not use this file except
// in compliance with the License. http://www.apache.org/licenses/LICENSE-2.0
#include <cuda_runtime.h>

#include <cstddef>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpsPerCta1024 = 1; // swept 1,2,4,8 -> 1
constexpr int kThreads4096 = 128; // swept 128,256,512,1024 -> 128
constexpr float kEpsilon = 1.0e-5f;
constexpr int kVariant = 2; // swept 0,1,2 -> 1
constexpr int kThreads8192 = 256; // swept 128,256,512 -> 256
constexpr int kUnroll8192 = 1; // swept 1,2,4 -> 1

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

// Library r510000_v1: one CTA per row, sum followed by an L2 re-read.
template <int N, int THREADS>
__global__ void __launch_bounds__(THREADS)
rms_norm_two_pass_kernel(const float* __restrict__ X, float* __restrict__ Y, size_t B) {
    const size_t row = blockIdx.x;
    if (row >= B) return;
    constexpr int kRounds = N / (4 * THREADS);
    static_assert(kRounds >= 1 && N % (4 * THREADS) == 0, "bad thread count");
    const float4* row_input = reinterpret_cast<const float4*>(X + row * N);
    float4* row_output = reinterpret_cast<float4*>(Y + row * N);
    float sum = 0.0f;
    #pragma unroll kUnroll8192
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
    #pragma unroll kUnroll8192
    for (int i = 0; i < kRounds; ++i) {
        float4 v = row_input[threadIdx.x + i * THREADS];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        row_output[threadIdx.x + i * THREADS] = v;
    }
}

// CUTLASS: XOR warp reduction then a dedicated shared broadcast slot.
template <int THREADS>
__device__ __forceinline__ float cutlass_cta_sum(float sum, float* acc) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    if (lane == 0) acc[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < THREADS / 32 ? acc[lane] : 0.0f;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        if (lane == 0) acc[THREADS / 32] = sum;
    }
    __syncthreads();
    return acc[THREADS / 32];
}

// Variant 1 translates CUTLASS bulk register load -> reduce -> vector store.
// Variant 2 combines its reduction with H1 shared staging: no global re-read.
template <int N, int THREADS, bool STAGE_SHARED>
__global__ void __launch_bounds__(THREADS)
rms_norm_cutlass_kernel(const float* __restrict__ X, float* __restrict__ Y, size_t B) {
    const size_t row = blockIdx.x;
    if (row >= B) return;
    constexpr int kRounds = N / (4 * THREADS);
    static_assert(kRounds >= 1 && N % (4 * THREADS) == 0, "bad thread count");
    const float4* in = reinterpret_cast<const float4*>(X + row * N);
    float4* out = reinterpret_cast<float4*>(Y + row * N);
    __shared__ float acc[THREADS / 32 + 1];
    __shared__ float4 staged[STAGE_SHARED ? N / 4 : 1];
    float4 values[STAGE_SHARED ? 1 : kRounds];
    float sum = 0.0f;
    if constexpr (STAGE_SHARED) {
        #pragma unroll kUnroll8192
        for (int i = 0; i < kRounds; ++i) {
            const int index = threadIdx.x + i * THREADS;
            const float4 v = in[index];
            staged[index] = v;
            sum = fmaf(v.x, v.x, sum);
            sum = fmaf(v.y, v.y, sum);
            sum = fmaf(v.z, v.z, sum);
            sum = fmaf(v.w, v.w, sum);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kRounds; ++i)
            values[i] = in[threadIdx.x + i * THREADS];
        #pragma unroll
        for (int i = 0; i < kRounds; ++i) {
            const float4 v = values[i];
            sum = fmaf(v.x, v.x, sum);
            sum = fmaf(v.y, v.y, sum);
            sum = fmaf(v.z, v.z, sum);
            sum = fmaf(v.w, v.w, sum);
        }
    }
    const float total = cutlass_cta_sum<THREADS>(sum, acc);
    const float scale = rsqrtf(total * (1.0f / static_cast<float>(N)) + kEpsilon);
    #pragma unroll
    for (int i = 0; i < kRounds; ++i) {
        const int index = threadIdx.x + i * THREADS;
        float4 v;
        if constexpr (STAGE_SHARED) v = staged[index];
        else v = values[i];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        out[index] = v;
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
            rms_norm_two_pass_kernel<8192, kThreads8192><<<static_cast<unsigned>(B), kThreads8192>>>(X, Y, B);
        } else if constexpr (kVariant == 1) {
            rms_norm_cutlass_kernel<8192, kThreads8192, false><<<static_cast<unsigned>(B), kThreads8192>>>(X, Y, B);
        } else if constexpr (kVariant == 2) {
            rms_norm_cutlass_kernel<8192, kThreads8192, true><<<static_cast<unsigned>(B), kThreads8192>>>(X, Y, B);
        }
    } else if (N == 16384) {
        rms_norm_row_kernel<16384, kThreads><<<static_cast<unsigned>(B), kThreads>>>(X, Y, B);
    } else {
        rms_norm_generic_kernel<<<static_cast<unsigned>(B), kThreads>>>(X, Y, B, N);
    }
}
