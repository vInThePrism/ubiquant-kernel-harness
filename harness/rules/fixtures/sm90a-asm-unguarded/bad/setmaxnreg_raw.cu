// setmaxnreg is sm_90a-only as well; an unguarded copy breaks the compute_90 PTX pass.
#include <cuda_runtime.h>
__global__ void __launch_bounds__(384, 1) k(float* o) {
    if (threadIdx.x >= 128) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    o[threadIdx.x] = 1.f;
}
extern "C" void solution(float* o, size_t n) { k<<<1, 384>>>(o); }
