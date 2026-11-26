#include <cuda_runtime.h>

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
__global__ void device_shape(const float* input, float* output, const size_t* shape,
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
        if (width == 10) return contiguous_grid<10, 8, Threads, 1>(input, output, outer);
        if ((alignment & 15) == 0) {
            if (width == 256) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                if constexpr (UseTma) {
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

}  // namespace

extern "C" void solution(const float* input, int dim, float* output,
                         const size_t* shape, size_t ndim) {
    if (dim < 0 || size_t(dim) >= ndim) return;
    const bool last = size_t(dim) == ndim - 1;
    if (last && ndim <= 2) {
        device_shape<32, true><<<32, 32>>>(input, output, shape, ndim, dim);
    } else if (last && ndim >= 4) {
        device_shape<128, true, true><<<8192, 128>>>(input, output, shape, ndim, dim);
    } else if (last) {
        device_shape<128, true><<<4096, 128>>>(input, output, shape, ndim, dim);
    } else if (ndim == 3 && dim == 1) {
        device_shape<256, false><<<512, 256>>>(input, output, shape, ndim, dim);
    } else {
        const unsigned blocks = ndim >= 4 ? 16384 : 384;
        device_shape<128, false><<<blocks, 128>>>(input, output, shape, ndim, dim);
    }
}
