// Run 实验室模板（CUDA C++）——只用于平台 "Run"，绝不用于 Submit。
//
// 原理：平台 Run 只用很小的 sample 检查正确性，但 solution() 是我们的代码。
// 第一次被调用时，本模板自己分配真实尺寸的缓冲区，对多个变体计时并 printf 结果；
// 然后用"正式变体"正常算出 sample 的答案，让 Run 照常通过。
//
// 输出格式（机器可读，由 harness/runlab/parse.py 解析）：
//   LAB_ENV key=value ...
//   LAB_ATTR variant=<v> regs=<n> local_bytes=<n> smem_static=<n> occ_blocks_per_sm=<n> threads=<n>
//   LAB variant=<v> shape=<s> median_us=<x> min_us=<y> reps=<r> max_abs_err=<e>
//   LAB_DONE elapsed_s=<t>
//
// 使用：
//   1. 在 "== 变体 ==" 区域写各个 kernel 和 launch 函数，登记到 kVariants。
//   2. kVariants[0] 应是可信的朴素实现，用来对照其余变体的数值误差。
//   3. kProduction 指定用哪个变体回答 sample。
//   4. 本示例是练习赛 "GEMM with Bias and ReLU"（tensara: gemm-relu），签名
//      solution(const float* A, const float* W, const float* b, float* C, size_t B, size_t N, size_t M)
//      C[B,M] = relu(A[B,N] @ W[M,N]^T + b[M])。换题时改 Args / kShapes / make/launch 即可。
//
// 预算：总时间超过 kBudgetSeconds 后跳过剩余测量（平台单次评测上限 5 分钟）。

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <vector>
#include <algorithm>

#ifndef RUNLAB_ENABLE
#define RUNLAB_ENABLE 1
#endif

static constexpr double kBudgetSeconds = 200.0;  // 留余量给编译和 sample 检查
static constexpr int kReps = 30;                  // 每个 (变体, shape) 计时次数
static constexpr int kWarmup = 3;
static constexpr bool kFlushL2 = true;            // 每次计时前写一个大缓冲区冲掉 L2（60 MiB）

// ===================== 题目参数 =====================
struct Args {
    const float* A; const float* W; const float* b; float* C;
    size_t B, N, M;
};
struct Shape { const char* name; size_t B, N, M; };
static const Shape kShapes[] = {
    {"B512_N6144_M1024", 512, 6144, 1024},
    {"B512_N8192_M1024", 512, 8192, 1024},
    {"B512_N8192_M2048", 512, 8192, 2048},
    {"B1024_N2048_M2048", 1024, 2048, 2048},
    {"B1024_N4096_M2048", 1024, 4096, 2048},
    {"B1024_N4096_M4096", 1024, 4096, 4096},
};

// ===================== 变体 =====================
// v0：朴素实现（每线程一个输出），作为数值对照
__global__ void k_naive(const float* A, const float* W, const float* b, float* C, size_t B, size_t N, size_t M) {
    size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t row = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    if (row >= B || col >= M) return;
    float acc = 0.f;
    for (size_t k = 0; k < N; ++k) acc = fmaf(A[row * N + k], W[col * N + k], acc);
    acc += b[col];
    C[row * M + col] = acc > 0.f ? acc : 0.f;
}
static void launch_naive(const Args& a) {
    dim3 blk(16, 16), grd((a.M + 15) / 16, (a.B + 15) / 16);
    k_naive<<<grd, blk>>>(a.A, a.W, a.b, a.C, a.B, a.N, a.M);
}

// v1：共享内存分块（示例；真实优化变体请替换/追加）
template <int T>
__global__ void k_tiled(const float* A, const float* W, const float* b, float* C, size_t B, size_t N, size_t M) {
    __shared__ float As[T][T + 1];
    __shared__ float Ws[T][T + 1];
    size_t row = size_t(blockIdx.y) * T + threadIdx.y;
    size_t col = size_t(blockIdx.x) * T + threadIdx.x;
    float acc = 0.f;
    for (size_t k0 = 0; k0 < N; k0 += T) {
        size_t ka = k0 + threadIdx.x;
        As[threadIdx.y][threadIdx.x] = (row < B && ka < N) ? A[row * N + ka] : 0.f;
        size_t wrow = size_t(blockIdx.x) * T + threadIdx.y;
        Ws[threadIdx.y][threadIdx.x] = (wrow < M && ka < N) ? W[wrow * N + ka] : 0.f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < T; ++k) acc = fmaf(As[threadIdx.y][k], Ws[threadIdx.x][k], acc);
        __syncthreads();
    }
    if (row < B && col < M) {
        acc += b[col];
        C[row * M + col] = acc > 0.f ? acc : 0.f;
    }
}
static void launch_tiled32(const Args& a) {
    dim3 blk(32, 32), grd((a.M + 31) / 32, (a.B + 31) / 32);
    k_tiled<32><<<grd, blk>>>(a.A, a.W, a.b, a.C, a.B, a.N, a.M);
}

struct Variant {
    const char* name;
    void (*launch)(const Args&);
    const void* kernel;   // 用于 cudaFuncGetAttributes / occupancy（可为 nullptr）
    int threads;          // 每 block 线程数（用于 occupancy）
    size_t dyn_smem;      // 动态共享内存字节
};
static const Variant kVariants[] = {
    {"naive", launch_naive, (const void*)k_naive, 256, 0},
    {"tiled32", launch_tiled32, (const void*)k_tiled<32>, 1024, 0},
};
static constexpr int kNumVariants = sizeof(kVariants) / sizeof(kVariants[0]);
static constexpr int kProduction = 1;  // 用哪个变体回答 sample

// ===================== 实验基础设施（一般无需改） =====================
__global__ void k_fill(float* p, size_t n, uint32_t seed) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(blockDim.x) * gridDim.x;
    for (; i < n; i += stride) {
        uint32_t x = uint32_t(i) * 2654435761u ^ (seed * 0x9E3779B9u);
        x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
        p[i] = (x >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f;  // [-1, 1)
    }
}
__global__ void k_maxabsdiff(const float* x, const float* y, size_t n, unsigned int* out) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(blockDim.x) * gridDim.x;
    float m = 0.f;
    for (; i < n; i += stride) {
        float d = fabsf(x[i] - y[i]);
        if (!(d == d)) d = 3.0e38f;  // NaN → 极大
        m = fmaxf(m, d);
    }
    atomicMax(out, __float_as_uint(m));  // 非负 float 的位模式与数值同序
}
static void fill(float* p, size_t n, uint32_t seed) { k_fill<<<1024, 256>>>(p, n, seed); }

static void print_env() {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    int clk = 0, memclk = 0, rt = 0, drv = 0;
    cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
    cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0);
    cudaRuntimeGetVersion(&rt); cudaDriverGetVersion(&drv);
    printf("LAB_ENV name=%s cc=%d.%d sms=%d smclk_khz=%d memclk_khz=%d bus_bits=%d l2=%d rt=%d drv=%d\n",
           p.name, p.major, p.minor, p.multiProcessorCount, clk, memclk, p.memoryBusWidth, p.l2CacheSize, rt, drv);
}

static void print_attrs() {
    for (int v = 0; v < kNumVariants; ++v) {
        const Variant& var = kVariants[v];
        if (!var.kernel) continue;
        cudaFuncAttributes a; cudaFuncGetAttributes(&a, var.kernel);
        int occ = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, var.kernel, var.threads, var.dyn_smem);
        printf("LAB_ATTR variant=%s regs=%d local_bytes=%zu smem_static=%zu occ_blocks_per_sm=%d threads=%d\n",
               var.name, a.numRegs, a.localSizeBytes, a.sharedSizeBytes, occ, var.threads);
    }
}

static void run_lab() {
    auto t_start = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };
    print_env();
    print_attrs();

    float* flush = nullptr;
    size_t flush_n = (size_t(128) << 20) / sizeof(float);  // 128 MiB > 60 MiB L2
    if (kFlushL2) cudaMalloc(&flush, flush_n * sizeof(float));
    unsigned int* d_err = nullptr; cudaMalloc(&d_err, sizeof(unsigned int));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    for (const Shape& s : kShapes) {
        size_t nA = s.B * s.N, nW = s.M * s.N, nb = s.M, nC = s.B * s.M;
        float *A, *W, *b, *C, *Cref;
        if (cudaMalloc(&A, nA * 4) || cudaMalloc(&W, nW * 4) || cudaMalloc(&b, nb * 4) ||
            cudaMalloc(&C, nC * 4) || cudaMalloc(&Cref, nC * 4)) {
            printf("LAB_ERROR shape=%s msg=alloc_failed\n", s.name);
            cudaGetLastError();
            continue;
        }
        // 参考结果（变体 0），固定种子
        fill(A, nA, 1); fill(W, nW, 2); fill(b, nb, 3);
        kVariants[0].launch(Args{A, W, b, Cref, s.B, s.N, s.M});
        cudaDeviceSynchronize();

        for (int v = 0; v < kNumVariants; ++v) {
            if (elapsed() > kBudgetSeconds) { printf("LAB_SKIP variant=%s shape=%s reason=budget\n", kVariants[v].name, s.name); continue; }
            const Variant& var = kVariants[v];
            // 正确性：同一输入对比参考
            fill(A, nA, 1); fill(W, nW, 2); fill(b, nb, 3);
            cudaMemset(C, 0xFF, nC * 4);  // NaN 预填
            var.launch(Args{A, W, b, C, s.B, s.N, s.M});
            cudaMemset(d_err, 0, sizeof(unsigned int));
            k_maxabsdiff<<<1024, 256>>>(C, Cref, nC, d_err);
            unsigned int err_bits = 0; cudaMemcpy(&err_bits, d_err, 4, cudaMemcpyDeviceToHost);
            float max_err; memcpy(&max_err, &err_bits, 4);
            cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) { printf("LAB_ERROR variant=%s shape=%s msg=%s\n", var.name, s.name, cudaGetErrorString(ce)); continue; }

            for (int w = 0; w < kWarmup; ++w) var.launch(Args{A, W, b, C, s.B, s.N, s.M});
            std::vector<float> ts;
            for (int r = 0; r < kReps; ++r) {
                fill(A, nA, 100 + r); fill(W, nW, 200 + r);  // 每次换输入
                if (kFlushL2) fill(flush, flush_n, r);
                cudaEventRecord(e0);
                var.launch(Args{A, W, b, C, s.B, s.N, s.M});
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                ts.push_back(ms * 1000.f);
            }
            std::sort(ts.begin(), ts.end());
            printf("LAB variant=%s shape=%s median_us=%.3f min_us=%.3f reps=%d max_abs_err=%.3e\n",
                   var.name, s.name, ts[ts.size() / 2], ts[0], (int)ts.size(), max_err);
        }
        cudaFree(A); cudaFree(W); cudaFree(b); cudaFree(C); cudaFree(Cref);
    }
    if (flush) cudaFree(flush);
    cudaFree(d_err); cudaEventDestroy(e0); cudaEventDestroy(e1);
    printf("LAB_DONE elapsed_s=%.1f\n", elapsed());
}

// ===================== 平台入口 =====================
extern "C" void solution(const float* A, const float* W, const float* b, float* C, size_t B, size_t N, size_t M) {
#if RUNLAB_ENABLE
    static bool lab_done = false;
    if (!lab_done) { lab_done = true; run_lab(); }
#endif
    kVariants[kProduction].launch(Args{A, W, b, C, B, N, M});
}
