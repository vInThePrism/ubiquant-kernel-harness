// Portions adapted from FlashInfer math.cuh and vLLM activation_kernels.cu.
// Copyright (c) 2023-2025 FlashInfer team.
// Copyright contributors to the vLLM project.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include <cuda_runtime.h>

namespace {
constexpr unsigned Threads = 256;
// 0=__ldcg, 1=__ldcs, 2=__ldg, 3=ld.global.nc.L1::no_allocate
constexpr int LoadMode = 0; // swept 1,2,3,0 -> 0
// 0=default store, 1=__stcs (evict-first streaming)
constexpr int StoreMode = 1; // swept 0,1 -> 1
constexpr unsigned BigVectors = 4; // swept 2,8,4 -> 4
constexpr int kVariant = 0; // swept 0,1,2 -> 0
constexpr unsigned TargetThreads = 128; // swept 128,256,512 -> 128
constexpr unsigned TargetVectors = 2; // swept 1,2,4 -> 2

__device__ __forceinline__ float4 load4(const float4* p) {
    if constexpr (LoadMode == 1) return __ldcs(p);
    else if constexpr (LoadMode == 2) return __ldg(p);
    else if constexpr (LoadMode == 3) {
        float4 v;
        asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
        return v;
    } else return __ldcg(p);
}

__device__ __forceinline__ void store4(float4* p, float4 v) {
    if constexpr (StoreMode == 1) __stcs(p, v);
    else *p = v;
}

__device__ __forceinline__ float selu(float x) {
    constexpr float scale = 1.0507009873554805f;
    constexpr float neg_scale = 1.7580993408473769f;
    const float near_zero = fmaf(x * x, fmaf(x, 1.0f / 6.0f, 0.5f), x);
    const float em1 = x > -0.03125f ? near_zero : __expf(x) - 1.0f;
    return x < 0.0f ? neg_scale * em1 : scale * x;
}

__device__ __forceinline__ float selu_exp2(float x) {
    constexpr float scale = 1.0507009873554805f;
    constexpr float neg_scale = 1.7580993408473769f;
    // exp2 below 2^-32 cannot affect the rounded negative saturation value.
    const float bounded = __saturatef(x * (-1.4426950408889634f / 32.0f));
    const float regular = fmaf(neg_scale, exp2f(-32.0f * bounded), -neg_scale);
    const float near_zero = fmaf(x * x, fmaf(x, 1.0f / 6.0f, 0.5f), x);
    const float negative = x > -0.03125f ? neg_scale * near_zero : regular;
    return x < 0.0f ? negative : scale * x;
}

template<bool UseExp2>
__device__ __forceinline__ float activate(float x) {
    if constexpr (UseExp2) return selu_exp2(x);
    else return selu(x);
}

// FlashInfer ptx_exp2, as used by library r409000_v2.
__device__ __forceinline__ float selu_ex2(float x) {
    constexpr float scale = 1.0507009873554805f;
    constexpr float neg_scale = 1.7580993408473769f;
    const float arg = fmaxf(x, -126.0f) * 1.4426950408889634f;
    float e;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(arg));
    const float regular = fmaf(neg_scale, e, -neg_scale);
    const float near_zero = fmaf(x * x, fmaf(x, 1.0f / 6.0f, 0.5f), x);
    return x < 0.0f ? (x > -0.03125f ? neg_scale * near_zero : regular) : scale * x;
}

template<int Mapping>
__device__ __forceinline__ size_t target_index(unsigned j, unsigned tile) {
    if constexpr (Mapping == 0) {
        return size_t(tile) * TargetThreads * TargetVectors + threadIdx.x + j * TargetThreads;
    } else if constexpr (Mapping == 1) {
        // Each issue round traverses one complete plane of CTA-sized segments.
        return (size_t(j) * gridDim.x + tile) * TargetThreads + threadIdx.x;
    } else {
        // vLLM packed loop on warp-sized logical segments rather than a whole row.
        const unsigned warp = threadIdx.x / warpSize;
        const unsigned lane = threadIdx.x % warpSize;
        return size_t(tile) * TargetThreads * TargetVectors
             + warp * warpSize * TargetVectors + lane + j * warpSize;
    }
}

template<int Mapping>
__global__ void selu_target(const float4* input, float4* output) {
    constexpr unsigned TileBytes = TargetThreads * TargetVectors * sizeof(float4);
    // Reuse the library's fixed 16 MiB rotation for all three address layouts.
    const unsigned tail = min(gridDim.x, unsigned((16u << 20) / TileBytes));
    const unsigned b = blockIdx.x;
    const unsigned tile = b < tail ? gridDim.x - tail + b : b - tail;
    float4 values[TargetVectors];
    #pragma unroll
    for (unsigned j = 0; j < TargetVectors; ++j)
        values[j] = load4(input + target_index<Mapping>(j, tile));
    #pragma unroll
    for (unsigned j = 0; j < TargetVectors; ++j) {
        const float4 v = values[j];
        __stwb(output + target_index<Mapping>(j, tile),
               make_float4(selu_ex2(v.x), selu_ex2(v.y), selu_ex2(v.z), selu_ex2(v.w)));
    }
}

template<unsigned Vectors, unsigned RotationMiB, bool UseExp2>
__global__ void selu_tiles(const float4* input, float4* output) {
    constexpr unsigned Tile = Threads * Vectors * 4;
    constexpr unsigned tail_tiles = (RotationMiB << 20) / (Tile * sizeof(float));
    const unsigned tail = min(gridDim.x, tail_tiles);
    const unsigned b = blockIdx.x;
    const unsigned tile = b < tail ? gridDim.x - tail + b : b - tail;
    // Each load/store round covers adjacent vectors across the entire CTA.
    const size_t i = size_t(tile) * (Tile / 4) + threadIdx.x;
    float4 values[Vectors];
    #pragma unroll
    for (unsigned j = 0; j < Vectors; ++j)
        values[j] = load4(input + i + j * Threads);
    #pragma unroll
    for (unsigned j = 0; j < Vectors; ++j) {
        const float4 v = values[j];
        const float4 y = make_float4(activate<UseExp2>(v.x), activate<UseExp2>(v.y), activate<UseExp2>(v.z), activate<UseExp2>(v.w));
        store4(output + i + j * Threads, y);
    }
}

__global__ void selu_scalar(const float* input, float* output, size_t count) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride)
        output[i] = selu(input[i]);
}

template<unsigned Vectors, unsigned RotationMiB, bool UseExp2>
void run_tiled(const float* input, float* output, size_t count) {
    constexpr unsigned Tile = Threads * Vectors * 4;
    if (!count) return;
    const size_t tiles = count / Tile;
    const bool aligned = ((reinterpret_cast<size_t>(input) | reinterpret_cast<size_t>(output)) & 15u) == 0;
    if (aligned && tiles && tiles <= 0x7fffffffu) {
        const auto* src = reinterpret_cast<const float4*>(input);
        auto* dst = reinterpret_cast<float4*>(output);
        const unsigned blocks = static_cast<unsigned>(tiles);
        const size_t bulk = tiles * Tile;
        // Plain launch: no persisting L2 window on the streamed output.
        selu_tiles<Vectors, RotationMiB, UseExp2><<<blocks, Threads>>>(src, dst);
        count -= bulk;
        if (!count) return;
        input += bulk;
        output += bulk;
    }
    const size_t needed = (count - 1) / Threads + 1;
    const unsigned blocks = static_cast<unsigned>(needed < 65535 ? needed : 65535);
    selu_scalar<<<blocks, Threads>>>(input, output, count);
}

void run_target(const float* input, float* output, size_t count) {
    if (!count) return;
    constexpr size_t Tile = size_t(TargetThreads) * TargetVectors * 4;
    const size_t tiles = count / Tile;
    const bool aligned = ((reinterpret_cast<size_t>(input) | reinterpret_cast<size_t>(output)) & 15u) == 0;
    if (aligned && tiles && tiles <= 0x7fffffffu) {
        const auto* src = reinterpret_cast<const float4*>(input);
        auto* dst = reinterpret_cast<float4*>(output);
        const unsigned blocks = static_cast<unsigned>(tiles);
        if constexpr (kVariant == 0)
            selu_target<0><<<blocks, TargetThreads>>>(src, dst);
        else if constexpr (kVariant == 1)
            selu_target<1><<<blocks, TargetThreads>>>(src, dst);
        else
            selu_target<2><<<blocks, TargetThreads>>>(src, dst);
        const size_t bulk = tiles * Tile;
        input += bulk;
        output += bulk;
        count -= bulk;
    }
    if (count) run_tiled<2, 32, false>(input, output, count);
}
}

extern "C" void solution(const float* input, float* output, size_t n, size_t m) {
    const size_t count = n * m;
    // Contiguous narrow rows, with more rows than columns; no exact-shape table.
    const bool power_two_cols = m && !(m & (m - 1));
    if (m <= 4096 && power_two_cols && n > m)
        run_target(input, output, count);
    else if (m > 4096 && !power_two_cols)
        run_tiled<2, 32, true>(input, output, count);
    else if (m > 4096 && power_two_cols && n >= m)
        run_tiled<BigVectors, 32, false>(input, output, count);
    else
        run_tiled<2, 32, false>(input, output, count);
}
