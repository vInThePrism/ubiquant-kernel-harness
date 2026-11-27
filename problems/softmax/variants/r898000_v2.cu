/*
From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

From Caffe2:

Copyright (c) 2016-present, Facebook Inc. All rights reserved.

All contributions by Facebook:
Copyright (c) 2016 Facebook Inc.

All contributions by Google:
Copyright (c) 2015 Google Inc.
All rights reserved.

All contributions by Yangqing Jia:
Copyright (c) 2015 Yangqing Jia
All rights reserved.

All contributions by Kakao Brain:
Copyright 2019-2020 Kakao Brain

All contributions by Cruise LLC:
Copyright (c) 2022 Cruise LLC.
All rights reserved.

All contributions by Tri Dao:
Copyright (c) 2024 Tri Dao.
All rights reserved.

All contributions by Arm:
Copyright (c) 2021, 2023-2025 Arm Limited and/or its affiliates

All contributions from Caffe:
Copyright(c) 2013, 2014, 2015, the respective contributors
All rights reserved.

All other contributions:
Copyright(c) 2015, 2016 the respective contributors
All rights reserved.

Caffe2 uses a copyright model similar to Caffe: each contributor holds
copyright over their contributions to Caffe2. The project versioning records
all such contribution and copyright details. If a contributor wants to further
mark their specific copyright on a particular contribution, they should
indicate their copyright solely in the commit message of the change when it is
committed.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

*/
#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace {

constexpr int kSmallStridedCols = 64; // swept 16,32,64 -> 64
constexpr int kFirstDimCols = 16; // swept 8,16,32 -> 16

__device__ __forceinline__ float negative_infinity() {
    return __int_as_float(0xff800000);
}

template<int Pack, bool Stream = false>
__device__ __forceinline__ void load_pack(const float* input, float* values) {
    if constexpr (Pack == 4) {
        const auto* address = reinterpret_cast<const float4*>(input);
        const float4 value = Stream ? __ldcg(address) : *address;
        values[0] = value.x; values[1] = value.y;
        values[2] = value.z; values[3] = value.w;
    } else if constexpr (Pack == 2) {
        const auto* address = reinterpret_cast<const float2*>(input);
        const float2 value = Stream ? __ldcg(address) : *address;
        values[0] = value.x; values[1] = value.y;
    } else {
        values[0] = Stream ? __ldcg(input) : *input;
    }
}

template<int Pack, bool Stream = false>
__device__ __forceinline__ void store_pack(float* output, const float* values, float inverse) {
    if constexpr (Pack == 4) {
        auto* address = reinterpret_cast<float4*>(output);
        const float4 value = make_float4(
            values[0] * inverse, values[1] * inverse, values[2] * inverse, values[3] * inverse);
        if constexpr (Stream) __stcs(address, value);
        else *address = value;
    } else if constexpr (Pack == 2) {
        auto* address = reinterpret_cast<float2*>(output);
        const float2 value = make_float2(values[0] * inverse, values[1] * inverse);
        if constexpr (Stream) __stcs(address, value);
        else *address = value;
    } else {
        if constexpr (Stream) __stcs(output, values[0] * inverse);
        else *output = values[0] * inverse;
    }
}

// FP32, unmasked forward specialization of PyTorch PersistentSoftmax.cuh.
// Flatten (threadIdx.x, threadIdx.y) into the one-dimensional launch.
constexpr int kPtThreads = 64; // swept 64,128,256 -> 64
constexpr int kPtWarpLimit = 32; // swept 8,16,32 -> 32
constexpr int kPtLargeCoverage = 131072; // swept 131072,262144,524288 -> 131072
constexpr int kPtMediumCoverage = 8192; // swept 8192,16384,32768 -> 8192
constexpr int kPtSmallBlocks = 16; // swept 8,16,32 -> 16
constexpr int kPtBatchCutoff = 64; // swept 64,128,256 -> 64
constexpr int kPtBatchSmall = 1; // swept 1,2,4 -> 1

// No grid-stride loop: each logical warp owns WARP_BATCH consecutive rows,
// just as in the reference. Extra launched blocks are masked by local_batches.
template<int Log2Elements>
__device__ __forceinline__ void pytorch_warp_forward(
    const float* src, float* dst, size_t batch_size, int element_count) {
    constexpr int NextPower = 1 << Log2Elements;
    constexpr int WarpSize = NextPower < kPtWarpLimit ? NextPower : kPtWarpLimit;
    constexpr int Iterations = NextPower / WarpSize;
    constexpr int Batch = NextPower <= kPtBatchCutoff ? kPtBatchSmall : 1;
    const int local_idx = threadIdx.x % WarpSize;
    const size_t first_batch =
        (size_t(blockDim.x / WarpSize) * blockIdx.x + threadIdx.x / WarpSize) * Batch;
    float elements[Batch][Iterations];
    float max_value[Batch];
    #pragma unroll
    for (int i = 0; i < Batch; ++i) {
        max_value[i] = negative_infinity();
        #pragma unroll
        for (int it = 0; it < Iterations; ++it) {
            const int index = local_idx + it * WarpSize;
            const float value = first_batch + i < batch_size && index < element_count
                ? src[(first_batch + i) * element_count + index] : negative_infinity();
            elements[i][it] = value;
            max_value[i] = max_value[i] > value ? max_value[i] : value;
        }
    }
    #pragma unroll
    for (int offset = WarpSize / 2; offset > 0; offset /= 2) {
        #pragma unroll
        for (int i = 0; i < Batch; ++i) {
            const float b = __shfl_xor_sync(0xffffffff, max_value[i], offset, WarpSize);
            max_value[i] = max_value[i] < b ? b : max_value[i];
        }
    }
    float sum[Batch] = {};
    #pragma unroll
    for (int i = 0; i < Batch; ++i) {
        #pragma unroll
        for (int it = 0; it < Iterations; ++it) {
            elements[i][it] = expf(elements[i][it] - max_value[i]);
            sum[i] += elements[i][it];
        }
    }
    #pragma unroll
    for (int offset = WarpSize / 2; offset > 0; offset /= 2) {
        #pragma unroll
        for (int i = 0; i < Batch; ++i)
            sum[i] += __shfl_xor_sync(0xffffffff, sum[i], offset, WarpSize);
    }
    #pragma unroll
    for (int i = 0; i < Batch; ++i) {
        #pragma unroll
        for (int it = 0; it < Iterations; ++it) {
            const int index = local_idx + it * WarpSize;
            if (first_batch + i < batch_size && index < element_count)
                dst[(first_batch + i) * element_count + index] =
                    sum[i] == 0 ? __int_as_float(0x7fffffff) : elements[i][it] / sum[i];
        }
    }
}

template<int Log2Elements>
__device__ __forceinline__ bool pytorch_dispatch(
    const float* input, float* output, size_t rows, int width) {
    constexpr int NextPower = 1 << Log2Elements;
    constexpr int WarpSize = NextPower < kPtWarpLimit ? NextPower : kPtWarpLimit;
    constexpr int Batch = NextPower <= kPtBatchCutoff ? kPtBatchSmall : 1;
    const size_t capacity = size_t(gridDim.x) * (blockDim.x / WarpSize) * Batch;
    if (rows > capacity) return false;
    pytorch_warp_forward<Log2Elements>(input, output, rows, width);
    return true;
}

template<int Width, int Group, int Threads, int Pack, bool Stream>
__device__ __forceinline__ void contiguous_tile(const float* input, float* output, size_t rows, size_t tile) {
    static_assert(Threads % 32 == 0 && 32 % Group == 0 && Width % Pack == 0);
    const size_t row = tile * (Threads / Group) + threadIdx.x / Group;
    const int lane = threadIdx.x % Group;
    constexpr int Steps = (Width + Group * Pack - 1) / (Group * Pack);
    float values[Steps][Pack];
    float peak = negative_infinity();
    #pragma unroll
    for (int step = 0; step < Steps; ++step) {
        const int col = (step * Group + lane) * Pack;
        if (row < rows && col < Width) {
            load_pack<Pack, Stream>(input + row * Width + col, values[step]);
        } else {
            #pragma unroll
            for (int v = 0; v < Pack; ++v) values[step][v] = negative_infinity();
        }
        #pragma unroll
        for (int v = 0; v < Pack; ++v) peak = fmaxf(peak, values[step][v]);
    }
    #pragma unroll
    for (int offset = Group / 2; offset > 0; offset /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset, Group));

    float sum = 0.0f;
    #pragma unroll
    for (int step = 0; step < Steps; ++step) {
        #pragma unroll
        for (int v = 0; v < Pack; ++v) {
            values[step][v] = __expf(values[step][v] - peak);
            sum += values[step][v];
        }
    }
    #pragma unroll
    for (int offset = Group / 2; offset > 0; offset /= 2)
        sum += __shfl_xor_sync(0xffffffff, sum, offset, Group);
    const float inverse = __frcp_rn(sum);
    #pragma unroll
    for (int step = 0; step < Steps; ++step) {
        const int col = (step * Group + lane) * Pack;
        if (row < rows && col < Width) store_pack<Pack, Stream>(output + row * Width + col, values[step], inverse);
    }
}

template<int Width, int Inner, int Cols, int RowGroups, int Pack, bool Stream>
__device__ __forceinline__ void strided_tile(const float* input, float* output, size_t tile, int thread) {
    constexpr int LanesPerRow = Cols / Pack;
    static_assert(Cols % Pack == 0 && Inner % Pack == 0 && Width % RowGroups == 0);
    static_assert(32 % LanesPerRow == 0 && (LanesPerRow * RowGroups) % 32 == 0);
    constexpr int Warps = LanesPerRow * RowGroups / 32;
    constexpr int Tiles = (Inner + Cols - 1) / Cols;
    constexpr int Steps = Width / RowGroups;
    const int lane = thread % LanesPerRow;
    const int row = thread / LanesPerRow;
    const int warp = thread / 32;
    const int col = (tile % Tiles) * Cols + lane * Pack;
    const size_t base = (tile / Tiles) * Width * Inner + row * Inner + col;
    __shared__ float peaks[Warps][Pack][LanesPerRow];
    __shared__ float sums[Warps][Pack][LanesPerRow];
    float values[Steps][Pack];
    float peak[Pack];
    #pragma unroll
    for (int v = 0; v < Pack; ++v) peak[v] = negative_infinity();
    #pragma unroll
    for (int step = 0; step < Steps; ++step) {
        if (col < Inner) {
            load_pack<Pack, Stream>(input + base + step * RowGroups * Inner, values[step]);
        } else {
            #pragma unroll
            for (int v = 0; v < Pack; ++v) values[step][v] = negative_infinity();
        }
        #pragma unroll
        for (int v = 0; v < Pack; ++v) peak[v] = fmaxf(peak[v], values[step][v]);
    }
    #pragma unroll
    for (int v = 0; v < Pack; ++v) {
        #pragma unroll
        for (int offset = 16; offset >= LanesPerRow; offset /= 2)
            peak[v] = fmaxf(peak[v], __shfl_xor_sync(0xffffffff, peak[v], offset));
        if constexpr (Warps > 1) {
            if ((thread % 32) < LanesPerRow) peaks[warp][v][lane] = peak[v];
        }
    }
    if constexpr (Warps > 1) {
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < Warps; ++w) {
            #pragma unroll
            for (int v = 0; v < Pack; ++v) peak[v] = fmaxf(peak[v], peaks[w][v][lane]);
        }
    }

    float sum[Pack] = {};
    #pragma unroll
    for (int step = 0; step < Steps; ++step) {
        #pragma unroll
        for (int v = 0; v < Pack; ++v) {
            values[step][v] = __expf(values[step][v] - peak[v]);
            sum[v] += values[step][v];
        }
    }
    #pragma unroll
    for (int v = 0; v < Pack; ++v) {
        #pragma unroll
        for (int offset = 16; offset >= LanesPerRow; offset /= 2)
            sum[v] += __shfl_xor_sync(0xffffffff, sum[v], offset);
        if constexpr (Warps > 1) {
            if ((thread % 32) < LanesPerRow) sums[warp][v][lane] = sum[v];
        }
    }
    if constexpr (Warps > 1) {
        __syncthreads();
        #pragma unroll
        for (int v = 0; v < Pack; ++v) sum[v] = 0.0f;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) {
            #pragma unroll
            for (int v = 0; v < Pack; ++v) sum[v] += sums[w][v][lane];
        }
    }
    #pragma unroll
    for (int v = 0; v < Pack; ++v) sum[v] = __frcp_rn(sum[v]);
    if (col < Inner) {
        #pragma unroll
        for (int step = 0; step < Steps; ++step) {
            float scaled[Pack];
            #pragma unroll
            for (int v = 0; v < Pack; ++v) scaled[v] = values[step][v] * sum[v];
            store_pack<Pack, Stream>(output + base + step * RowGroups * Inner, scaled, 1.0f);
        }
    }
}

template<bool IsContiguous>
__device__ __forceinline__ void general_row(const float* input, float* output, size_t width,
                                           size_t inner, size_t rows, size_t thread) {
    const size_t row = IsContiguous ? thread / 32 : thread;
    const size_t lane = IsContiguous ? threadIdx.x % 32 : 0;
    if (row >= rows) return;
    constexpr size_t Step = IsContiguous ? 32 : 1;
    const size_t base = row / inner * width * inner + row % inner;
    float peak = negative_infinity();
    for (size_t d = lane; d < width; d += Step) peak = fmaxf(peak, input[base + d * inner]);
    if constexpr (IsContiguous) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
    }
    float sum = 0.0f;
    for (size_t d = lane; d < width; d += Step) sum += __expf(input[base + d * inner] - peak);
    if constexpr (IsContiguous) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            sum += __shfl_xor_sync(0xffffffff, sum, offset);
    }
    const float inverse = __frcp_rn(sum);
    for (size_t d = lane; d < width; d += Step)
        output[base + d * inner] = __expf(input[base + d * inner] - peak) * inverse;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ unsigned shared_address(const void* pointer) {
    return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void tma_load(float* tile, const float* input, unsigned long long* barrier, int bytes) {
    const unsigned address = shared_address(barrier);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(address), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(shared_address(tile)), "l"(input), "r"(bytes), "r"(address) : "memory");
}

__device__ __forceinline__ void tma_wait(unsigned long long* barrier) {
    asm volatile("{ .reg .pred ready; WAIT_TILE: "
                 "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready, [%0], 0; "
                 "@!ready bra WAIT_TILE; }" :: "r"(shared_address(barrier)) : "memory");
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void tma_contiguous_tile(
    const float* input, float* output, size_t tile_number) {
    constexpr int Rows = 8, Width = 256, Elements = Rows * Width;
    __shared__ __align__(128) float tile[Elements];
    __shared__ unsigned long long barrier;
    const size_t base = tile_number * Elements;
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                     :: "r"(shared_address(&barrier)) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) tma_load(tile, input + base, &barrier, Elements * sizeof(float));
    tma_wait(&barrier);
    contiguous_tile<Width, 16, 128, 4, false>(tile, output + base, Rows, 0);
}
#endif

template<int Width, int Group, int Threads, int Pack, bool Stream = false>
__device__ __forceinline__ void contiguous_grid(const float* input, float* output, size_t rows) {
    constexpr int RowsPerTile = Threads / Group;
    const size_t tiles = (rows + RowsPerTile - 1) / RowsPerTile;
    for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x)
        contiguous_tile<Width, Group, Threads, Pack, Stream>(input, output, rows, tile);
}

template<int Width, int Inner, int Cols, int RowGroups, int Pack>
__device__ __forceinline__ void strided_grid(const float* input, float* output, size_t outer) {
    const size_t tiles = outer * ((Inner + Cols - 1) / Cols);
    for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        strided_tile<Width, Inner, Cols, RowGroups, Pack, false>(input, output, tile, threadIdx.x);
        // Shared reductions from this tile must finish before the next tile reuses them.
        if (tile + gridDim.x < tiles) __syncthreads();
    }
}

template<int Threads, bool Last, bool UseTma = false>
__device__ __forceinline__ void shape_body(const float* input, float* output, const size_t* shape,
                                          size_t ndim, size_t dim) {
    const size_t width = shape[dim];
    size_t outer = 1, inner = 1;
    for (size_t axis = 0; axis < dim; ++axis) outer *= shape[axis];
    if constexpr (!Last) {
        for (size_t axis = dim + 1; axis < ndim; ++axis) inner *= shape[axis];
    }
    if (width == 0 || outer == 0 || inner == 0) return;
    const size_t alignment = reinterpret_cast<size_t>(input) | reinterpret_cast<size_t>(output);

    if constexpr (Last) {
        // The reference's short contiguous-row domain; larger or under-covered
        // tensors retain the original grid-stride implementation.
        if (width == 10 && pytorch_dispatch<4>(input, output, outer, 10)) return;
        if (width == 256 && pytorch_dispatch<8>(input, output, outer, 256)) return;
        if (width == 512 && pytorch_dispatch<9>(input, output, outer, 512)) return;

        if (width == 10) return contiguous_grid<10, 8, Threads, 1>(input, output, outer);
        if ((alignment & 15) == 0) {
            if (width == 256) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                if constexpr (UseTma && Threads == 128) {
                    if (outer >= 32768 && outer % 8 == 0) {
                        const size_t tiles = outer / 8;
                        for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
                            tma_contiguous_tile(input, output, tile);
                            if (tile + gridDim.x < tiles) __syncthreads();
                        }
                        return;
                    }
                }
#endif
                return contiguous_grid<256, 16, Threads, 4>(input, output, outer);
            }
            if (width == 512) return contiguous_grid<512, 32, Threads, 4, true>(input, output, outer);
        }
    } else if constexpr (Threads == 256) {
        if (width == 128 && inner == 256) {
            // Keep 256 threads and 16 row groups; widen the contiguous row
            // segment with float2/float4 instead of introducing cluster exchange.
            if ((alignment & 15) == 0)
                return strided_grid<128, 256, kSmallStridedCols, 16,
                                    kSmallStridedCols / 16>(input, output, outer);
            return strided_grid<128, 256, 16, 16, 1>(input, output, outer);
        }
        if (width == 1024 && inner == 1024) {
            if ((alignment & 7) == 0) return strided_grid<1024, 1024, 16, 32, 2>(input, output, outer);
            return strided_grid<1024, 1024, 8, 32, 1>(input, output, outer);
        }
    } else {
        if (width == 128 && inner == 128) {
            if ((alignment & 15) == 0) return strided_grid<128, 128, 64, 8, 4>(input, output, outer);
            return strided_grid<128, 128, 32, 4, 1>(input, output, outer);
        }
        if (width == 256 && inner == 2500) {
            // 2500 is divisible by four: every guarded pack, including the
            // final partial column tile, lies entirely inside its row.
            if ((alignment & 15) == 0)
                return strided_grid<256, 2500, kFirstDimCols, 16,
                                    kFirstDimCols / 8>(input, output, outer);
            return strided_grid<256, 2500, 8, 16, 1>(input, output, outer);
        }
    }

    const size_t rows = outer * inner;
    const size_t first = size_t(blockIdx.x) * Threads + threadIdx.x;
    const size_t step = size_t(gridDim.x) * Threads;
    const size_t tasks = Last ? rows * 32 : rows;
    for (size_t task = first; task < tasks; task += step)
        general_row<Last>(input, output, width, inner, rows, task);
}

template<int Threads, bool Last, bool UseTma = false>
__global__ void device_shape(const float* input, float* output, const size_t* shape,
                             size_t ndim, size_t dim) {
    shape_body<Threads, Last, UseTma>(input, output, shape, ndim, dim);
}

// ---- Variants for long strided reductions (ndim==3, dim==1) ----
// 0 = current strided_grid<1024,1024,16,32,2> (one CTA owns a whole 1024-row column tile)
// 1 = QuACK-style cluster split: the reduction axis of one column tile is split
//     across ClusterN CTAs; per-column max/sum are exchanged through DSMEM.
// 2 = variant 1 + streaming cache hints (__ldcg / __stcs).
constexpr int kVariant = 2; // swept 0,1,2 -> 0
constexpr int kClusterN = 4; // swept 2,4,8 -> 4
constexpr int kClusterCols = 16; // swept 16,32,64 -> 16
constexpr int kClusterCtas = 4096; // swept 1024,2048,4096 -> 4096

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
template<int Width, int Cols, int ClusterN, bool Stream>
__device__ __forceinline__ void cluster_strided_grid(const float* input, float* output,
                                                     size_t outer, size_t inner) {
    namespace cg = cooperative_groups;
    constexpr int Threads = 256;
    constexpr int Pack = Cols >= 32 ? 4 : 2;
    constexpr int LanesPerRow = Cols / Pack;
    constexpr int RowGroups = Threads / LanesPerRow;
    constexpr int Warps = Threads / 32;
    constexpr int RowsPerCta = Width / ClusterN;
    constexpr int Steps = RowsPerCta / RowGroups;
    static_assert(Width % ClusterN == 0 && RowsPerCta % RowGroups == 0 && Steps >= 1);
    static_assert(32 % LanesPerRow == 0 && Cols % Pack == 0);
    __shared__ float partial[Warps][Cols];
    __shared__ float cta_max[Cols];
    __shared__ float cta_sum[Cols];
    cg::cluster_group cluster = cg::this_cluster();
    const unsigned rank = cluster.block_rank();
    const int thread = threadIdx.x;
    const int lane = thread % LanesPerRow;
    const int row = thread / LanesPerRow;
    const int warp = thread / 32;
    const size_t tiles_per_outer = inner / Cols;
    const size_t tiles = outer * tiles_per_outer;
    const size_t clusters = gridDim.x / ClusterN;
    const float* remote_max[ClusterN];
    const float* remote_sum[ClusterN];
    #pragma unroll
    for (int r = 0; r < ClusterN; ++r) {
        remote_max[r] = cluster.map_shared_rank(cta_max, r);
        remote_sum[r] = cluster.map_shared_rank(cta_sum, r);
    }
    // Loop bounds depend only on the cluster index: every CTA of a cluster
    // executes the same number of cluster barriers.
    for (size_t tile = blockIdx.x / ClusterN; tile < tiles; tile += clusters) {
        const size_t col = (tile % tiles_per_outer) * Cols + lane * Pack;
        const size_t base = (tile / tiles_per_outer) * Width * inner +
                            (size_t(rank) * RowsPerCta + row) * inner + col;
        float values[Steps][Pack];
        float peak[Pack];
        #pragma unroll
        for (int v = 0; v < Pack; ++v) peak[v] = negative_infinity();
        #pragma unroll
        for (int step = 0; step < Steps; ++step) {
            load_pack<Pack, Stream>(input + base + size_t(step) * RowGroups * inner, values[step]);
            #pragma unroll
            for (int v = 0; v < Pack; ++v) peak[v] = fmaxf(peak[v], values[step][v]);
        }
        #pragma unroll
        for (int v = 0; v < Pack; ++v) {
            #pragma unroll
            for (int offset = 16; offset >= LanesPerRow; offset /= 2)
                peak[v] = fmaxf(peak[v], __shfl_xor_sync(0xffffffff, peak[v], offset));
            if ((thread % 32) < LanesPerRow) partial[warp][lane * Pack + v] = peak[v];
        }
        __syncthreads();
        if (thread < Cols) {
            float m = partial[0][thread];
            #pragma unroll
            for (int w = 1; w < Warps; ++w) m = fmaxf(m, partial[w][thread]);
            cta_max[thread] = m;
        }
        cluster.sync();  // cta_max visible cluster-wide; partial reads finished
        #pragma unroll
        for (int v = 0; v < Pack; ++v) {
            peak[v] = negative_infinity();
            #pragma unroll
            for (int r = 0; r < ClusterN; ++r) peak[v] = fmaxf(peak[v], remote_max[r][lane * Pack + v]);
        }
        float sum[Pack] = {};
        #pragma unroll
        for (int step = 0; step < Steps; ++step) {
            #pragma unroll
            for (int v = 0; v < Pack; ++v) {
                values[step][v] = __expf(values[step][v] - peak[v]);
                sum[v] += values[step][v];
            }
        }
        #pragma unroll
        for (int v = 0; v < Pack; ++v) {
            #pragma unroll
            for (int offset = 16; offset >= LanesPerRow; offset /= 2)
                sum[v] += __shfl_xor_sync(0xffffffff, sum[v], offset);
            if ((thread % 32) < LanesPerRow) partial[warp][lane * Pack + v] = sum[v];
        }
        __syncthreads();
        if (thread < Cols) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < Warps; ++w) s += partial[w][thread];
            cta_sum[thread] = s;
        }
        // All remote cta_max reads happened before this barrier, so the next
        // tile may overwrite cta_max; cta_sum is next written only after the
        // next tile's first cluster barrier, after all remote sum reads.
        cluster.sync();
        #pragma unroll
        for (int v = 0; v < Pack; ++v) {
            float s = 0.0f;
            #pragma unroll
            for (int r = 0; r < ClusterN; ++r) s += remote_sum[r][lane * Pack + v];
            sum[v] = __frcp_rn(s);
        }
        #pragma unroll
        for (int step = 0; step < Steps; ++step) {
            float scaled[Pack];
            #pragma unroll
            for (int v = 0; v < Pack; ++v) scaled[v] = values[step][v] * sum[v];
            store_pack<Pack, Stream>(output + base + size_t(step) * RowGroups * inner, scaled, 1.0f);
        }
    }
    cluster.sync();  // keep shared memory alive until remote readers finish
}
#endif

template<int ClusterN, int Cols, bool Stream>
__global__ void __cluster_dims__(ClusterN, 1, 1) __launch_bounds__(256)
cluster_shape(const float* input, float* output, const size_t* shape, size_t ndim, size_t dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const size_t width = shape[dim];
    size_t outer = 1, inner = 1;
    for (size_t axis = 0; axis < dim; ++axis) outer *= shape[axis];
    for (size_t axis = dim + 1; axis < ndim; ++axis) inner *= shape[axis];
    constexpr size_t PackBytes = (Cols >= 32 ? 4 : 2) * sizeof(float);
    const size_t alignment = reinterpret_cast<size_t>(input) | reinterpret_cast<size_t>(output);
    // Uniform condition across the grid: either all CTAs take the cluster path or none.
    if (width == 1024 && outer > 0 && inner > 0 && inner % Cols == 0 &&
        (alignment & (PackBytes - 1)) == 0)
        return cluster_strided_grid<1024, Cols, ClusterN, Stream>(input, output, outer, inner);
#endif
    shape_body<256, false>(input, output, shape, ndim, dim);
}

}  // namespace

extern "C" void solution(const float* input, int dim, float* output,
                         const size_t* shape, size_t ndim) {
    if (dim < 0 || size_t(dim) >= ndim) return;
    const bool last = size_t(dim) == ndim - 1;
    if (last && ndim <= 2) {
        device_shape<kPtThreads, true><<<kPtSmallBlocks, kPtThreads>>>(input, output, shape, ndim, dim);
    } else if (last && ndim >= 4) {
        device_shape<kPtThreads, true, true><<<((kPtLargeCoverage + kPtThreads / 32 - 1) / (kPtThreads / 32)), kPtThreads>>>(input, output, shape, ndim, dim);
    } else if (last) {
        device_shape<kPtThreads, true><<<((kPtMediumCoverage + kPtThreads / 32 - 1) / (kPtThreads / 32)), kPtThreads>>>(input, output, shape, ndim, dim);
    } else if (ndim == 3 && dim == 1) {
        if constexpr (kVariant == 0)
            device_shape<256, false><<<512, 256>>>(input, output, shape, ndim, dim);
        else
            cluster_shape<kClusterN, kClusterCols, kVariant == 2>
                <<<(kClusterCtas / kClusterN) * kClusterN, 256>>>(input, output, shape, ndim, dim);
    } else {
        const unsigned blocks = ndim >= 4 ? 16384 : 384;
        device_shape<128, false><<<blocks, 128>>>(input, output, shape, ndim, dim);
    }
}
