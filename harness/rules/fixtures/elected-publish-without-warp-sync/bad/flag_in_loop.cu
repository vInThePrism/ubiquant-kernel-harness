// Ring of slots consumed by a warp; lane 0 marks the slot empty each iteration (no warp sync).
#include <cuda_runtime.h>
__global__ void consume(const float* ring, volatile int* empty_flag, float* out, int iters, int slot_elems) {
    int lane = threadIdx.x & 31;
    float acc = 0.f;
    for (int it = 0; it < iters; ++it) {
        const float* slot = ring + (it % 4) * slot_elems;
        for (int i = lane; i < slot_elems; i += 32) acc += slot[i];
        if ((threadIdx.x & 31) == 0) {
            __threadfence_block();
            empty_flag[it % 4] = it + 1;
        }
    }
    out[threadIdx.x] = acc;
}
extern "C" void solution(const float* r, int* f, float* o, size_t n, size_t e) {
    consume<<<1, 32>>>(r, f, o, (int)n, (int)e);
}
