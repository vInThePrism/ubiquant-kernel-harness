// The same register rebalance, assembled only where the arch-specific feature set exists.
#include <cuda_runtime.h>
__global__ void __launch_bounds__(384, 1) k(float* o) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    if (threadIdx.x >= 128) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
#endif
    o[threadIdx.x] = 1.f;
}
extern "C" void solution(float* o, size_t n) { k<<<1, 384>>>(o); }
