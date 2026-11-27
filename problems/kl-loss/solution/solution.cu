#include <cuda_runtime.h>
#include <math.h>

__global__ void kl(const float* p, const float* t, float* out, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = t[i];
    const float safe = fmaxf(x, 1e-10f);
    out[i] = x > 0.0f ? safe * (logf(safe) - logf(fmaxf(p[i], 1e-10f))) : 0.0f;
}

extern "C" void solution(const float* p, const float* t, float* out, size_t n) {
    if (n) kl<<<(n + 255) / 256, 256>>>(p, t, out, n);
}
