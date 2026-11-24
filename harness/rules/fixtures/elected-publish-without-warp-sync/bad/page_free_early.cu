// Paged KV gather: each warp reads one KV page, then lane 0 returns the page to the free list.
// Bug: lane 0 can publish the free before lanes 1..31 finish reading the page.
#include <cuda_runtime.h>
__global__ void gather_and_free(const float* __restrict__ pages, const int* __restrict__ page_of,
                                int* free_list, int* free_top, float* out, int page_elems) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    int page = page_of[warp];
    float acc = 0.f;
    for (int i = lane; i < page_elems; i += 32) acc += pages[(size_t)page * page_elems + i];
    if (lane == 0) {
        int slot = atomicAdd(free_top, 1);
        free_list[slot] = page;
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) out[warp] = acc;
}
extern "C" void solution(const float* p, const int* q, int* f, int* t, float* o, size_t n, size_t e) {
    gather_and_free<<<(unsigned)((n * 32 + 255) / 256), 256>>>(p, q, f, t, o, (int)e);
}
