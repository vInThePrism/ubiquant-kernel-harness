#include <cuda_runtime.h>

#include <cstddef>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpsPerCta1024 = 1; // swept 1,2,4,8 -> 1
constexpr int kThreads4096 = 128; // swept 128,256,512,1024 -> 128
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

// ---------------------------------------------------------------------------
// N=8192 tier: persistent CTA, whole-row bulk async copy (cp.async.bulk, sm_90)
// into a STAGES-deep shared ring, one barrier per row for the reduction.
// STORE_TMA=false: output written from registers with float4 stores.
// STORE_TMA=true : scaled row written back in place to smem, then one bulk store.
// ---------------------------------------------------------------------------
constexpr int kVariant = 1;          // swept 0,1,2 -> 0
constexpr int kStagesTma = 4;        // swept 2,3,4 -> 4
constexpr int kCtasPerSmTma = 2;     // swept 1,2,4 -> 2
constexpr int kThreadsTma = 256;

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(unsigned long long* bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_wait(unsigned long long* bar, unsigned parity) {
    unsigned ok = 0;
    do {
        asm volatile("{\n\t.reg .pred p;\n\t"
                     "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
                     "selp.u32 %0, 1, 0, p;\n\t}"
                     : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    } while (!ok);
}

__device__ __forceinline__ void bulk_load(void* dst, const void* src, unsigned bytes, unsigned long long* bar) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void bulk_store(void* dst, const void* src, unsigned bytes) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                 :: "l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

template <int N, int THREADS, int STAGES, bool STORE_TMA>
__global__ void __launch_bounds__(THREADS)
rms_norm_bulk_kernel(const float* __restrict__ X, float* __restrict__ Y, size_t B) {
    extern __shared__ __align__(128) unsigned char smem_raw[];
    float* ring = reinterpret_cast<float*>(smem_raw);
    __shared__ __align__(8) unsigned long long full_bar[STAGES];
    __shared__ float warp_sums[2][THREADS / 32];

    constexpr unsigned kRowBytes = static_cast<unsigned>(N) * 4u;
    constexpr int kVec = N / (4 * THREADS);
    static_assert(kVec >= 1 && N % (4 * THREADS) == 0, "bad thread count");

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t first = blockIdx.x;
    const size_t stride = gridDim.x;
    const int count = first < B ? static_cast<int>((B - first + stride - 1) / stride) : 0;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s)
            mbar_init(&full_bar[s], 1u);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (tid == 0) {
        for (int s = 0; s < STAGES && s < count; ++s)
            bulk_load(ring + s * N, X + (first + s * stride) * N, kRowBytes, &full_bar[s]);
    }

    for (int it = 0; it < count; ++it) {
        const int s = it % STAGES;
        const unsigned parity = static_cast<unsigned>((it / STAGES) & 1);
        mbar_wait(&full_bar[s], parity);

        float4* sbuf = reinterpret_cast<float4*>(ring + s * N);
        float4 values[kVec];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < kVec; ++i) {
            const float4 v = sbuf[tid + i * THREADS];
            values[i] = v;
            sum = fmaf(v.x, v.x, sum);
            sum = fmaf(v.y, v.y, sum);
            sum = fmaf(v.z, v.z, sum);
            sum = fmaf(v.w, v.w, sum);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        if (lane == 0)
            warp_sums[it & 1][warp] = sum;
        __syncthreads();  // all smem reads of buffer s done; partial sums published
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < THREADS / 32; ++w)
            total += warp_sums[it & 1][w];
        const float scale = rsqrtf(total * (1.0f / static_cast<float>(N)) + kEpsilon);
        const size_t row = first + static_cast<size_t>(it) * stride;

        if constexpr (!STORE_TMA) {
            if (tid == 0 && it + STAGES < count) {
                fence_proxy_async();
                bulk_load(ring + s * N, X + (first + (it + STAGES) * stride) * N, kRowBytes, &full_bar[s]);
            }
            float4* out = reinterpret_cast<float4*>(Y + row * N);
            #pragma unroll
            for (int i = 0; i < kVec; ++i) {
                float4 v = values[i];
                v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
                out[tid + i * THREADS] = v;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < kVec; ++i) {
                float4 v = values[i];
                v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
                sbuf[tid + i * THREADS] = v;
            }
            fence_proxy_async();
            __syncthreads();  // scaled row complete in smem
            if (tid == 0) {
                bulk_store(Y + row * N, sbuf, kRowBytes);
                // Refill the previous buffer once its store has finished reading smem.
                if (it >= 1 && it - 1 + STAGES < count) {
                    asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                    const int ps = (it - 1) % STAGES;
                    bulk_load(ring + ps * N, X + (first + (it - 1 + STAGES) * stride) * N,
                              kRowBytes, &full_bar[ps]);
                }
            }
        }
    }
    if constexpr (STORE_TMA) {
        if (tid == 0)
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
}

template <int N, int THREADS, int STAGES, bool STORE_TMA>
void launch_bulk(const float* X, float* Y, size_t B) {
    auto kernel = rms_norm_bulk_kernel<N, THREADS, STAGES, STORE_TMA>;
    constexpr size_t kSmem = static_cast<size_t>(STAGES) * N * sizeof(float);
    static int sm_count = 0;
    static int occupancy = 1;
    if (sm_count == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel, THREADS, kSmem);
        if (occupancy < 1)
            occupancy = 1;
        if (sm_count < 1)
            sm_count = 1;
    }
    const int per_sm = kCtasPerSmTma < occupancy ? kCtasPerSmTma : occupancy;
    size_t grid = static_cast<size_t>(sm_count) * per_sm;
    if (grid > B)
        grid = B;
    kernel<<<static_cast<unsigned>(grid), THREADS, kSmem>>>(X, Y, B);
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
            launch_bulk<8192, kThreadsTma, kStagesTma, false>(X, Y, B);
        } else {
            launch_bulk<8192, kThreadsTma, kStagesTma, true>(X, Y, B);
        }
    } else if (N == 16384) {
        rms_norm_row_kernel<16384, kThreads><<<static_cast<unsigned>(B), kThreads>>>(X, Y, B);
    } else {
        rms_norm_generic_kernel<<<static_cast<unsigned>(B), kThreads>>>(X, Y, B, N);
    }
}
