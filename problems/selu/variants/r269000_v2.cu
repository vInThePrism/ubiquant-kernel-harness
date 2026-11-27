// Portions (ptx_exp2) adapted from FlashInfer (include/flashinfer/math.cuh),
// Copyright (c) 2023-2025 by FlashInfer team. Licensed under the Apache License, Version 2.0.
#include <cuda_runtime.h>

namespace {
constexpr unsigned Threads = 256;
// Rewrite round, 1.5:1 aspect class (6144x4096) path:
// 0 = library r409000_v2: CTA-strided tile + ex2.approx + stwb;
// 1 = new: per-CTA cp.async.bulk (TMA bulk) global->smem, compute in smem, bulk smem->global;
// 2 = variant 0 + ld.global.cg.L2::256B read requests.
constexpr int kVariant = 2; // swept 0,1,2 -> 0
constexpr unsigned TargetVectors = 2; // swept 1,2,4 -> 2
constexpr unsigned BulkBytes = 16384; // swept 8192,16384,32768 -> 16384
// 0=__ldcg, 1=__ldcs, 2=__ldg, 3=ld.global.nc.L1::no_allocate
constexpr int LoadMode = 0; // swept 1,2,3,0 -> 0
// 0=default store, 1=__stcs (evict-first streaming)
constexpr int StoreMode = 1; // swept 0,1 -> 1
constexpr unsigned BigVectors = 4; // swept 2,8,4 -> 4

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

// FlashInfer math.cuh ptx_exp2.
__device__ __forceinline__ float ptx_exp2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float selu_ex2(float x) {
    constexpr float scale = 1.0507009873554805f;
    constexpr float neg_scale = 1.7580993408473769f;
    const float regular = fmaf(neg_scale, ptx_exp2(fmaxf(x, -126.0f) * 1.4426950408889634f), -neg_scale);
    const float near_zero = fmaf(x * x, fmaf(x, 1.0f / 6.0f, 0.5f), x);
    const float negative = x > -0.03125f ? neg_scale * near_zero : regular;
    return x < 0.0f ? negative : scale * x;
}

__device__ __forceinline__ float4 selu_ex2_4(float4 v) {
    return make_float4(selu_ex2(v.x), selu_ex2(v.y), selu_ex2(v.z), selu_ex2(v.w));
}

__device__ __forceinline__ float4 load4_l2_256(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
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

// Variants 0/2: CTA-strided tile, ex2.approx math, write-back store.
template<unsigned Vectors, unsigned RotationMiB, bool L2Wide>
__global__ void selu_tiles_ex2(const float4* input, float4* output) {
    constexpr unsigned Tile = Threads * Vectors * 4;
    constexpr unsigned tail_tiles = (RotationMiB << 20) / (Tile * sizeof(float));
    const unsigned tail = min(gridDim.x, tail_tiles);
    const unsigned b = blockIdx.x;
    const unsigned tile = b < tail ? gridDim.x - tail + b : b - tail;
    const size_t i = size_t(tile) * (Tile / 4) + threadIdx.x;
    float4 values[Vectors];
    #pragma unroll
    for (unsigned j = 0; j < Vectors; ++j) {
        if constexpr (L2Wide) values[j] = load4_l2_256(input + i + j * Threads);
        else values[j] = load4(input + i + j * Threads);
    }
    #pragma unroll
    for (unsigned j = 0; j < Vectors; ++j)
        __stwb(output + i + j * Threads, selu_ex2_4(values[j]));
}

// Variant 1: one bulk async copy per CTA tile (single stage, no warp specialization).
// Thread 0 inits the mbarrier, arms expect_tx and issues the bulk load; all threads
// wait on phase 0, compute their slice in place, fence generic->async proxy, sync,
// then thread 0 issues the bulk store and waits for its smem reads before exiting.
template<unsigned Bytes>
__global__ __launch_bounds__(Threads) void selu_bulk(const float4* input, float4* output) {
    constexpr unsigned Vecs = Bytes / 16;
    __shared__ __align__(128) float4 buf[Vecs];
    __shared__ __align__(8) unsigned long long bar;
    const size_t base = size_t(blockIdx.x) * Vecs;
    const unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(&bar));
    const unsigned buf_addr = static_cast<unsigned>(__cvta_generic_to_shared(buf));
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar_addr) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(bar_addr), "r"(Bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(buf_addr), "l"(input + base), "r"(Bytes), "r"(bar_addr) : "memory");
    }
    __syncthreads();
    unsigned done = 0;
    while (!done) {
        asm volatile("{\n\t.reg .pred p;\n\t"
                     "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\t"
                     "selp.u32 %0, 1, 0, p;\n\t}"
                     : "=r"(done) : "r"(bar_addr) : "memory");
    }
    #pragma unroll
    for (unsigned j = 0; j < Vecs / Threads; ++j) {
        const unsigned k = threadIdx.x + j * Threads;
        buf[k] = selu_ex2_4(buf[k]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                     :: "l"(output + base), "r"(buf_addr), "r"(Bytes) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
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

template<int Variant>
void run_target(const float* input, float* output, size_t count) {
    if (!count) return;
    constexpr size_t Tile = Variant == 1 ? BulkBytes / 4 : size_t(Threads) * TargetVectors * 4;
    const size_t tiles = count / Tile;
    const bool aligned = ((reinterpret_cast<size_t>(input) | reinterpret_cast<size_t>(output)) & 15u) == 0;
    if (aligned && tiles && tiles <= 0x7fffffffu) {
        const auto* src = reinterpret_cast<const float4*>(input);
        auto* dst = reinterpret_cast<float4*>(output);
        const unsigned blocks = static_cast<unsigned>(tiles);
        if constexpr (Variant == 1) selu_bulk<BulkBytes><<<blocks, Threads>>>(src, dst);
        else selu_tiles_ex2<TargetVectors, 16, Variant == 2><<<blocks, Threads>>>(src, dst);
        const size_t bulk = tiles * Tile;
        count -= bulk;
        if (!count) return;
        input += bulk;
        output += bulk;
    }
    const size_t needed = (count - 1) / Threads + 1;
    const unsigned blocks = static_cast<unsigned>(needed < 65535 ? needed : 65535);
    selu_scalar<<<blocks, Threads>>>(input, output, count);
}
}

extern "C" void solution(const float* input, float* output, size_t n, size_t m) {
    const size_t count = n * m;
    const size_t lo = n < m ? n : m, hi = n < m ? m : n;
    // Aspect-ratio class (1:1 < hi/lo <= 1.5, lo multiple of 1024): target path.
    if (lo >= 1024 && lo % 1024 == 0 && hi > lo && 2 * hi <= 3 * lo)
        run_target<kVariant>(input, output, count);
    else if (count == 4096u * 7168u)
        run_tiled<2, 32, true>(input, output, count);
    else if (count == 8192u * 8192u)
        run_tiled<BigVectors, 32, false>(input, output, count);
    else
        run_tiled<2, 32, false>(input, output, count);
}
