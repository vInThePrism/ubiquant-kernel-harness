#include <cuda_runtime.h>

#include <cstddef>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpsPerCta1024 = 1; // swept 1,2,4,8 -> 1
constexpr int kThreads4096 = 128; // swept 128,256,512,1024 -> 128
constexpr int kRowThreads4096 = 128; // swept 32,64,128 -> 128
constexpr int kRowsPerCta4096 = 1; // swept 1,2,4,8 -> 1
constexpr float kEpsilon = 1.0e-5f;
constexpr int kVariant = 0; // swept 0,1,2 -> 0
constexpr int kSplit16384 = 8; // swept 4,8,16 -> 8
constexpr int kSplitThreads16384 = 256; // swept 128,256,512 -> 256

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

// Two-stage split-row experiment. Each CTA owns a contiguous, aligned tile.
// No inter-CTA synchronization inside either kernel; launch order publishes sums.
template <int SPLITS, int THREADS>
__global__ void __launch_bounds__(THREADS)
rms_norm_partial16384_kernel(const float* __restrict__ X,
                             float* __restrict__ partial) {
    constexpr int kTileVectors = 16384 / (4 * SPLITS);
    const size_t row = blockIdx.x / SPLITS;
    const int tile = blockIdx.x % SPLITS;
    const float4* input = reinterpret_cast<const float4*>(X + row * 16384)
                          + tile * kTileVectors;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < kTileVectors; i += THREADS) {
        const float4 v = input[i];
        sum = fmaf(v.x, v.x, sum);
        sum = fmaf(v.y, v.y, sum);
        sum = fmaf(v.z, v.z, sum);
        sum = fmaf(v.w, v.w, sum);
    }
    __shared__ float warp_sums[THREADS / 32];
    sum = block_sum<THREADS>(sum, warp_sums);
    if (threadIdx.x == 0)
        partial[row * SPLITS + tile] = sum;
}

template <int SPLITS, int THREADS, bool STAGE_INPUT>
__global__ void __launch_bounds__(THREADS)
rms_norm_apply16384_kernel(const float* __restrict__ X,
                           float* __restrict__ Y,
                           const float* __restrict__ partial) {
    constexpr int kTileVectors = 16384 / (4 * SPLITS);
    const size_t row = blockIdx.x / SPLITS;
    const int tile = blockIdx.x % SPLITS;
    const int lane = threadIdx.x & 31;
    const float4* input = reinterpret_cast<const float4*>(X + row * 16384)
                          + tile * kTileVectors;
    float4* output = reinterpret_cast<float4*>(Y + row * 16384)
                     + tile * kTileVectors;
    extern __shared__ float4 staged[];
    // H1 combination: start tile loads before the row-scale dependency chain.
    if constexpr (STAGE_INPUT) {
        for (int i = threadIdx.x; i < kTileVectors; i += THREADS)
            staged[i] = input[i];
    }
    // Every warp independently reads the same SPLITS partials: no CTA reduction.
    float sum = lane < SPLITS ? partial[row * SPLITS + lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    const float scale = rsqrtf(sum * (1.0f / 16384.0f) + kEpsilon);
    if constexpr (STAGE_INPUT)
        __syncthreads();
    for (int i = threadIdx.x; i < kTileVectors; i += THREADS) {
        float4 v;
        if constexpr (STAGE_INPUT)
            v = staged[i];
        else
            v = input[i];
        v.x *= scale;
        v.y *= scale;
        v.z *= scale;
        v.w *= scale;
        output[i] = v;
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
        } else if constexpr (kVariant == 1 || kVariant == 2) {
            static float* partial = nullptr;
            static size_t capacity = 0;
            const size_t required = B * kSplit16384;
            if (required > capacity) {
                if (partial != nullptr)
                    cudaFree(partial);
                cudaMalloc(reinterpret_cast<void**>(&partial), required * sizeof(float));
                capacity = required;
            }
            const unsigned grid = static_cast<unsigned>(B * kSplit16384);
            rms_norm_partial16384_kernel<kSplit16384, kSplitThreads16384>
                <<<grid, kSplitThreads16384>>>(X, partial);
            constexpr size_t kStageBytes = kVariant == 2 ? 16384 * sizeof(float) / kSplit16384 : 0;
            rms_norm_apply16384_kernel<kSplit16384, kSplitThreads16384, kVariant == 2>
                <<<grid, kSplitThreads16384, kStageBytes>>>(X, Y, partial);
        }
    } else {
        rms_norm_generic_kernel<<<static_cast<unsigned>(B), kThreads>>>(X, Y, B, N);
    }
}
