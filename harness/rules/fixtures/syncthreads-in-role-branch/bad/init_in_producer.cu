// Pipeline init (which contains __syncthreads) moved into the producer branch.
#include <cuda_runtime.h>
struct KH_PIPE_ab { struct Storage {}; __device__ static void init(Storage&) { __syncthreads(); } };
__device__ __forceinline__ bool kh_role_load() { return (threadIdx.x >> 5) == 0; }
using Pipe = KH_PIPE_ab;
__global__ void k(float* y) {
    __shared__ Pipe::Storage s;
    if (kh_role_load()) {
        Pipe::init(s);
        y[threadIdx.x] = 1.f;
    } else {
        y[threadIdx.x] = 2.f;
    }
}
extern "C" void solution(float* y, size_t n) { k<<<1, 64>>>(y); }
