// Consumer issues wgmma on the stage, then releases it at once: the producer can refill
// the slot while the tensor core still reads it.
#include <cuda_runtime.h>
struct KH_PIPE_kv { struct Storage {};
  __device__ static void consumer_wait(Storage&, unsigned) {} __device__ static void consumer_release(Storage&, unsigned) {} };
using P = KH_PIPE_kv;
// wgmma exists only in the sm_90a feature set; nvcc -arch=sm_90a also builds compute_90 PTX, so guard it.
__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_commit() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void wgmma_wait() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
__device__ void mma(unsigned long long da, unsigned long long db, float (&d)[4]) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db));
#endif
}
__global__ void k(float* out, unsigned iters) {
    __shared__ P::Storage s;
    float d[4] = {};
    for (unsigned it = 0; it < iters; ++it) {
        P::consumer_wait(s, it);
        wgmma_fence();
        mma(0, 0, d);
        wgmma_commit();
        P::consumer_release(s, it);
    }
    wgmma_wait<0>();
    out[threadIdx.x] = d[0];
}
extern "C" void solution(float* o, size_t n) { k<<<1, 128>>>(o, (unsigned)n); }
