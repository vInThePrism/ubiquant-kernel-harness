#include <cuda_runtime.h>

namespace {
constexpr unsigned Threads = 256;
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

__global__ void selu_scalar(const float* input, float* output, size_t count) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride)
        output[i] = selu(input[i]);
}

// ---- #0-class path (small problems, <= 2^24 elements): three variants ----
constexpr int kVariant = 2; // swept 0,1,2 -> 0
constexpr unsigned TargetVectors = 2; // swept 1,2,4 -> 2
constexpr unsigned TargetK = 2; // swept 2,4,8 -> 2
constexpr unsigned TargetRotation = 0; // swept 0,16,48,32 -> 0

// SM: 1=__stcs, 2=__stwb. K consecutive tiles per CTA, all loads issued first.
template<unsigned V, unsigned K, unsigned RotMiB, bool UseExp2, int SM>
__global__ void selu_ktiles(const float4* input, float4* output, unsigned ntiles) {
    constexpr unsigned Tile = Threads * V * 4;
    constexpr unsigned Group = Tile * K;
    constexpr unsigned tail_groups = (RotMiB << 20) / (Group * sizeof(float));
    const unsigned tail = min(gridDim.x, tail_groups);
    const unsigned b = blockIdx.x;
    const unsigned group = b < tail ? gridDim.x - tail + b : b - tail;
    const unsigned base = group * K;
    float4 values[K * V];
    #pragma unroll
    for (unsigned k = 0; k < K; ++k) {
        if (K == 1 || base + k < ntiles) {
            const size_t i = size_t(base + k) * (Tile / 4) + threadIdx.x;
            #pragma unroll
            for (unsigned j = 0; j < V; ++j)
                values[k * V + j] = __ldcg(input + i + j * Threads);
        }
    }
    #pragma unroll
    for (unsigned k = 0; k < K; ++k) {
        if (K == 1 || base + k < ntiles) {
            const size_t i = size_t(base + k) * (Tile / 4) + threadIdx.x;
            #pragma unroll
            for (unsigned j = 0; j < V; ++j) {
                const float4 v = values[k * V + j];
                const float4 y = make_float4(activate<UseExp2>(v.x), activate<UseExp2>(v.y),
                                             activate<UseExp2>(v.z), activate<UseExp2>(v.w));
                if constexpr (SM == 2) __stwb(output + i + j * Threads, y);
                else __stcs(output + i + j * Threads, y);
            }
        }
    }
}

template<unsigned V, unsigned K, unsigned RotMiB, bool UseExp2, int SM>
void run_ktiled(const float* input, float* output, size_t count) {
    constexpr unsigned Tile = Threads * V * 4;
    if (!count) return;
    const size_t tiles = count / Tile;
    const bool aligned = ((reinterpret_cast<size_t>(input) | reinterpret_cast<size_t>(output)) & 15u) == 0;
    if (aligned && tiles && tiles <= 0x7fffffffu) {
        const unsigned ntiles = static_cast<unsigned>(tiles);
        const unsigned blocks = (ntiles + K - 1) / K;
        selu_ktiles<V, K, RotMiB, UseExp2, SM><<<blocks, Threads>>>(
            reinterpret_cast<const float4*>(input), reinterpret_cast<float4*>(output), ntiles);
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

void run_small(const float* input, float* output, size_t count) {
    if constexpr (kVariant == 0)        // library r409000_v2: CTA tile + ex2 + stwb
        run_ktiled<TargetVectors, 1, 32, true, 2>(input, output, count);
    else if constexpr (kVariant == 1)   // K consecutive tiles per CTA, fewer/larger CTAs
        run_ktiled<TargetVectors, TargetK, 32, true, 2>(input, output, count);
    else                                // variant 0 with swept L2 rotation window
        run_ktiled<TargetVectors, 1, TargetRotation, true, 2>(input, output, count);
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
}

extern "C" void solution(const float* input, float* output, size_t n, size_t m) {
    const size_t count = n * m;
    // SELU is elementwise. Shapes with the same element count share the tuning.
    if (count == 6144u * 4096u)
        run_tiled<2, 16, false>(input, output, count);
    else if (count == 4096u * 7168u)
        run_tiled<2, 32, true>(input, output, count);
    else if (count == 8192u * 8192u)
        run_tiled<BigVectors, 32, false>(input, output, count);
    else if (count <= (size_t(1) << 24))  // small problems: fixed-overhead dominated
        run_small(input, output, count);
    else
        run_tiled<2, 32, false>(input, output, count);
}
