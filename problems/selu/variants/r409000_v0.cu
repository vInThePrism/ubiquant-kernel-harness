// Portions (selu_split loop structure, ptx_exp2) adapted from FlashInfer
// (include/flashinfer/activation.cuh, include/flashinfer/math.cuh),
// Copyright (c) 2023-2025 by FlashInfer team. Licensed under the Apache License, Version 2.0.
#include <cuda_runtime.h>

namespace {
constexpr unsigned Threads = 256;
// 0=__ldcg, 1=__ldcs, 2=__ldg, 3=ld.global.nc.L1::no_allocate
constexpr int LoadMode = 0; // swept 1,2,3,0 -> 0
// 0=default store, 1=__stcs (evict-first streaming), 3=__stwb
constexpr int StoreMode = 1; // swept 0,1 -> 1
constexpr unsigned BigVectors = 4; // swept 2,8,4 -> 4
// Rewrite round, 6144x4096-class path:
// 0 = current CTA-strided tile kernel (2 float4/thread, 16 MiB rotation);
// 1 = FlashInfer split loop: CTA owns a contiguous chunk, unroll-1 loop of SplitUnroll independent loads;
// 2 = variant 0 mapping + FlashInfer ex2.approx.ftz math + write-back store.
constexpr int kVariant = 0; // swept 0,1,2 -> 2
constexpr unsigned SplitUnroll = 4; // swept 2,4,8 -> 4
constexpr unsigned SplitIters = 2; // swept 1,2,4 -> 2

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

template<int Mode = StoreMode>
__device__ __forceinline__ void store4(float4* p, float4 v) {
    if constexpr (Mode == 1) __stcs(p, v);
    else if constexpr (Mode == 3) __stwb(p, v);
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

// FlashInfer math.cuh ptx_exp2.
__device__ __forceinline__ float ptx_exp2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float selu_ex2(float x) {
    constexpr float scale = 1.0507009873554805f;
    constexpr float neg_scale = 1.7580993408473769f;
    // Clamp keeps the argument finite for -inf/huge negatives; result saturates to -neg_scale.
    const float regular = fmaf(neg_scale, ptx_exp2(fmaxf(x, -126.0f) * 1.4426950408889634f), -neg_scale);
    const float near_zero = fmaf(x * x, fmaf(x, 1.0f / 6.0f, 0.5f), x);
    const float negative = x > -0.03125f ? neg_scale * near_zero : regular;
    return x < 0.0f ? negative : scale * x;
}

template<bool UseExp2>
__device__ __forceinline__ float activate(float x) {
    if constexpr (UseExp2) return selu_exp2(x);
    else return selu(x);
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

// Variant 2: same mapping as selu_tiles, ex2.approx math and write-back store.
template<unsigned Vectors, unsigned RotationMiB>
__global__ void selu_tiles_ex2(const float4* input, float4* output) {
    constexpr unsigned Tile = Threads * Vectors * 4;
    constexpr unsigned tail_tiles = (RotationMiB << 20) / (Tile * sizeof(float));
    const unsigned tail = min(gridDim.x, tail_tiles);
    const unsigned b = blockIdx.x;
    const unsigned tile = b < tail ? gridDim.x - tail + b : b - tail;
    const size_t i = size_t(tile) * (Tile / 4) + threadIdx.x;
    float4 values[Vectors];
    #pragma unroll
    for (unsigned j = 0; j < Vectors; ++j)
        values[j] = load4(input + i + j * Threads);
    #pragma unroll
    for (unsigned j = 0; j < Vectors; ++j) {
        const float4 v = values[j];
        store4<3>(output + i + j * Threads,
                  make_float4(selu_ex2(v.x), selu_ex2(v.y), selu_ex2(v.z), selu_ex2(v.w)));
    }
}

// Variant 1: FlashInfer act_and_mul_split_kernel structure. Each CTA owns a contiguous
// chunk and walks it with an unroll-1 loop, issuing Unroll independent loads per step.
template<unsigned Unroll, unsigned Iters>
__global__ __launch_bounds__(Threads) void selu_split(const float4* input, float4* output) {
    constexpr unsigned Step = Threads * Unroll;
    size_t base = size_t(blockIdx.x) * (size_t(Step) * Iters) + threadIdx.x;
    #pragma unroll 1
    for (unsigned it = 0; it < Iters; ++it, base += Step) {
        float4 values[Unroll];
        #pragma unroll
        for (unsigned j = 0; j < Unroll; ++j)
            values[j] = load4(input + base + j * Threads);
        #pragma unroll
        for (unsigned j = 0; j < Unroll; ++j) {
            const float4 v = values[j];
            store4(output + base + j * Threads, make_float4(selu(v.x), selu(v.y), selu(v.z), selu(v.w)));
        }
    }
}

__global__ void selu_scalar(const float* input, float* output, size_t count) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride)
        output[i] = selu(input[i]);
}

void run_scalar(const float* input, float* output, size_t count) {
    const size_t needed = (count - 1) / Threads + 1;
    const unsigned blocks = static_cast<unsigned>(needed < 65535 ? needed : 65535);
    selu_scalar<<<blocks, Threads>>>(input, output, count);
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
    run_scalar(input, output, count);
}

template<int Variant>
void run_target(const float* input, float* output, size_t count) {
    if constexpr (Variant == 0) {
        run_tiled<2, 16, false>(input, output, count);
    } else {
        if (!count) return;
        constexpr size_t Tile = Variant == 1 ? size_t(Threads) * SplitUnroll * SplitIters * 4
                                             : size_t(Threads) * 2 * 4;
        const size_t tiles = count / Tile;
        const bool aligned = ((reinterpret_cast<size_t>(input) | reinterpret_cast<size_t>(output)) & 15u) == 0;
        if (aligned && tiles && tiles <= 0x7fffffffu) {
            const auto* src = reinterpret_cast<const float4*>(input);
            auto* dst = reinterpret_cast<float4*>(output);
            const unsigned blocks = static_cast<unsigned>(tiles);
            if constexpr (Variant == 1) selu_split<SplitUnroll, SplitIters><<<blocks, Threads>>>(src, dst);
            else selu_tiles_ex2<2, 16><<<blocks, Threads>>>(src, dst);
            const size_t bulk = tiles * Tile;
            count -= bulk;
            if (!count) return;
            input += bulk;
            output += bulk;
        }
        run_scalar(input, output, count);
    }
}
}

extern "C" void solution(const float* input, float* output, size_t n, size_t m) {
    const size_t count = n * m;
    // SELU is elementwise. Shapes with the same element count share the tuning.
    if (count == 6144u * 4096u)
        run_target<kVariant>(input, output, count);
    else if (count == 4096u * 7168u)
        run_tiled<2, 32, true>(input, output, count);
    else if (count == 8192u * 8192u)
        run_tiled<BigVectors, 32, false>(input, output, count);
    else
        run_tiled<2, 32, false>(input, output, count);
}
