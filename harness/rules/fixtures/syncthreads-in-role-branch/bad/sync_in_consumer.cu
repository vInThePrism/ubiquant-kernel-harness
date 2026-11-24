// Warp-specialized reduction: the math role re-synchronizes with __syncthreads() inside its
// branch, but the load warp never reaches it -> hang.
#include <cuda_runtime.h>
__device__ __forceinline__ unsigned kh_warp_id() { return __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0); }
__device__ __forceinline__ bool kh_role_load() { return kh_warp_id() == 0; }
__device__ __forceinline__ bool kh_role_math() { return kh_warp_id() - 1u < 4u; }
__global__ void k(const float* x, float* y) {
    __shared__ float tile[128];
    if (kh_role_load()) {
        for (int i = threadIdx.x; i < 128; i += 32) tile[i] = x[blockIdx.x * 128 + i];
    } else if (kh_role_math()) {
        __syncthreads();
        y[blockIdx.x * 128 + threadIdx.x - 32] = tile[threadIdx.x - 32] * 2.f;
    }
}
extern "C" void solution(const float* x, float* y, size_t n) { k<<<(unsigned)(n / 128), 160>>>(x, y); }
