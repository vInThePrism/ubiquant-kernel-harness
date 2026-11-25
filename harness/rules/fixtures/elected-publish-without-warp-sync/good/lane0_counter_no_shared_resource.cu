// Lane 0 adds a warp-reduced value: the shuffle reduction already synchronized the warp.
#include <cuda_runtime.h>
__global__ void sum(const float* x, float* total, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < n ? x[i] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncwarp();
    if ((threadIdx.x & 31) == 0) atomicAdd(total, v);
}
extern "C" void solution(const float* x, float* t, size_t n) { sum<<<(unsigned)((n + 255) / 256), 256>>>(x, t, (int)n); }
