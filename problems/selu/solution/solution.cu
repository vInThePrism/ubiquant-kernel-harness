#include <cuda_runtime.h>

namespace {
constexpr unsigned Threads = 256;
constexpr size_t WindowBytes = 64u << 20;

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
        values[j] = __ldcg(input + i + j * Threads);
    #pragma unroll
    for (unsigned j = 0; j < Vectors; ++j) {
        const float4 v = values[j];
        const float4 y = make_float4(activate<UseExp2>(v.x), activate<UseExp2>(v.y), activate<UseExp2>(v.z), activate<UseExp2>(v.w));
        output[i + j * Threads] = y;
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
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeAccessPolicyWindow;
        auto& window = attr.val.accessPolicyWindow;
        window.base_ptr = dst;
        window.num_bytes = bulk * sizeof(float) < WindowBytes ? bulk * sizeof(float) : WindowBytes;
        window.hitRatio = 1.0f;
        window.hitProp = cudaAccessPropertyPersisting;
        window.missProp = cudaAccessPropertyNormal;
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(blocks);
        config.blockDim = dim3(Threads);
        config.attrs = &attr;
        config.numAttrs = 1;
        const cudaError_t launch_status = cudaLaunchKernelEx(&config, selu_tiles<Vectors, RotationMiB, UseExp2>, src, dst);
        if (launch_status == cudaErrorInvalidValue || launch_status == cudaErrorNotSupported ||
            launch_status == cudaErrorInvalidConfiguration) {
            (void)cudaGetLastError();
            selu_tiles<Vectors, RotationMiB, UseExp2><<<blocks, Threads>>>(src, dst);
        }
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
        run_tiled<4, 32, false>(input, output, count);
    else
        run_tiled<2, 32, false>(input, output, count);
}
