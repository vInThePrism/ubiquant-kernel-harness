// Same gather as the bad fixture; __syncwarp() orders every lane's last read before the free.
#include <cuda_runtime.h>
__global__ void gather_and_free(const float* __restrict__ pages, const int* __restrict__ page_of,
                                int* free_list, int* free_top, float* out, int page_elems) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    int page = page_of[warp];
    float acc = 0.f;
    for (int i = lane; i < page_elems; i += 32) acc += pages[(size_t)page * page_elems + i];
    __syncwarp();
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
