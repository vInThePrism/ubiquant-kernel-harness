// Only the math warps meet at a named barrier inside their branch: legal.
#include <cuda_runtime.h>
__device__ __forceinline__ bool kh_role_math() { return (threadIdx.x >> 5) >= 1; }
#define KH_NBAR_epi_SYNC() asm volatile("bar.sync 1, 128;" ::: "memory")
__global__ void k(float* y) {
    __shared__ float t[128];
    __syncthreads();
    if (kh_role_math()) {
        t[threadIdx.x - 32] = threadIdx.x;
        KH_NBAR_epi_SYNC();
        y[threadIdx.x] = t[159 - threadIdx.x];
    }
}
extern "C" void solution(float* y, size_t n) { k<<<1, 160>>>(y); }
