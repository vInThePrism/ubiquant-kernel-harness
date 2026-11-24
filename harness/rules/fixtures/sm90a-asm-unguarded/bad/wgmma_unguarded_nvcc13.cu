// Preserved compile escape (2026-11-24): nvcc 13.0.88 `-arch=sm_90a` also assembles compute_90 PTX;
// ptxas: "Instruction 'wgmma.fence' not supported on .target 'sm_90'". Lint and schedule checks passed.
// Same loop; the stage is released only after wgmma.wait_group retires the group that read it.
#include <cuda_runtime.h>
struct KH_PIPE_kv { struct Storage {};
  __device__ static void consumer_wait(Storage&, unsigned) {} __device__ static void consumer_release(Storage&, unsigned) {} };
using P = KH_PIPE_kv;
__device__ void mma(unsigned long long da, unsigned long long db, float (&d)[4]) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db));
}
__global__ void k(float* out, unsigned iters) {
    __shared__ P::Storage s;
    float d[4] = {};
    for (unsigned it = 0; it < iters; ++it) {
        P::consumer_wait(s, it);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        mma(0, 0, d);
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        P::consumer_release(s, it);
    }
    out[threadIdx.x] = d[0];
}
extern "C" void solution(float* o, size_t n) { k<<<1, 128>>>(o, (unsigned)n); }
