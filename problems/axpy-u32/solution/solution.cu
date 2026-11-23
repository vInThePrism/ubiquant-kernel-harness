// @schedule
// {
//   "version": 1,
//   "algorithm": {"family": "affine-u32", "partition": "one lane per element", "inputs": ["x", "y"], "steps": [{"op": "map", "reads": ["x", "y"], "result": "out"}], "outputs": ["out"]},
//   "tile": [1, 128, 1],
//   "block": [128, 1, 1],
//   "roles": {"workers": 4},
//   "buffers": {},
//   "edges": []
// }
// @parameters
constexpr int KH_TILE_M = 1;
constexpr int KH_TILE_N = 128;
constexpr int KH_TILE_K = 1;
constexpr int KH_BLOCK_X = 128;
constexpr int KH_BLOCK_Y = 1;
constexpr int KH_BLOCK_Z = 1;
// @end-schedule
#include <cuda_runtime.h>
// @uint32-map 3*x+y
__device__ unsigned scalar(unsigned x, unsigned y) {
    return ((3u * x) + y); // @uint32-result
}
__global__ void affine(const unsigned* x,const unsigned* y,unsigned* z,size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i<n) z[i]=scalar(x[i],y[i]);
}
extern "C" void solution(const unsigned* x,const unsigned* y,unsigned* z,size_t n) {
    affine<<<(n+KH_BLOCK_X-1)/KH_BLOCK_X,KH_BLOCK_X>>>(x,y,z,n);
}
