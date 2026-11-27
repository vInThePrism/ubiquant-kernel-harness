"""在更大的 Hopper 卡（H100/H200，132 SM）上模拟 H20 的 78 个 SM。

为什么要模拟：访存受限 kernel 要跑满带宽，每个 SM 同时在路上的数据 ≈ 带宽 × 访存延迟 ÷ SM 数。
H20 4.0 TB/s ÷ 78 SM ≈ 51 GB/s/SM，H100 3.35 TB/s ÷ 132 ≈ 25 GB/s/SM；整卡 H100 上调出来的 CTA 数、
每线程加载量都会偏小。把 kernel 限制在 78 个 SM 上，每 SM 带宽变成 ≈43 GB/s，波数也和 H20 一致。

两件事（都只在设置 HARNESS_EMULATE_SMS=78 时生效，提交到平台的代码一个字不改）：

1. **占位 kernel**（本文件的 H20Emu）：计时区之前在一个 non-blocking stream 上启动 (设备 SM 数 − 78) 个 CTA。
   每个 CTA 申请满共享内存、1024 线程、每线程 64 个寄存器 → 一个 SM 上放不下任何别的 CTA。它们只做
   __nanosleep 空转，不碰显存，所以不占带宽、几乎不耗电。主机等它们全部驻留后再计时，测完写停止标志。
   占位 CTA 自带超时（HARNESS_EMU_HOLD_MS，默认 2000 ms），即使主机异常也不会把 GPU 卡死。
2. **SM 数谎报**（h20_emu.h，编译时 -include）：cudaDeviceGetAttribute(MultiProcessorCount) 和
   cudaGetDeviceProperties 返回 78，persistent kernel 按 78 个 SM 开 CTA。

自检：`python -m harness.local.emu_h20 --check` 在占位状态下启动 4×SM 个小 CTA，记录每个 CTA 的 %smid，
不同 SM 数必须等于 78；同时测一个拷贝 kernel 在模拟前后的带宽。

ncu 会把 kernel 一个个串行重放，占位 kernel 没法和被测 kernel 同时跑，所以 profile 不做模拟
（memdiag 的波数已按 78 SM 换算）。
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

CU_SOURCE = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <chrono>

static __device__ __forceinline__ unsigned long long kh_now() {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
static __device__ __forceinline__ unsigned kh_smid() {
    unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id)); return id;
}

// 1024 线程 × 64 寄存器 = 整个寄存器堆；动态共享内存申请到上限。一个 SM 只放得下一个，且放不下别人。
__global__ void __launch_bounds__(1024, 1) kh_occupy(volatile int* stop, int* arrived, unsigned long long hold_ns) {
    extern __shared__ unsigned char kh_smem[];
    unsigned r[56];
    #pragma unroll
    for (int i = 0; i < 56; ++i) r[i] = threadIdx.x * (i + 1);
    unsigned long long start = kh_now();
    if (threadIdx.x == 0) { kh_smem[0] = 1; __threadfence_system(); atomicAdd_system(arrived, 1); }
    while (*stop == 0 && kh_now() - start < hold_ns) {
        __nanosleep(2000);
        #pragma unroll
        for (int i = 0; i < 56; ++i) r[i] = r[i] * 1664525u + 1013904223u;
    }
    unsigned acc = 0;
    #pragma unroll
    for (int i = 0; i < 56; ++i) acc ^= r[i];
    if (acc == 0x9e3779b9u && kh_smem[0] == 7) *(volatile int*)arrived = (int)acc;   // 让寄存器保持存活
}

__global__ void kh_probe(unsigned* seen) { if (threadIdx.x == 0) seen[blockIdx.x] = kh_smid(); }

__global__ void kh_copy(const float4* __restrict__ a, float4* __restrict__ b, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = a[i];
}

static cudaStream_t g_stream = nullptr;
static volatile int* g_stop = nullptr;  static int* g_stop_dev = nullptr;
static volatile int* g_arrived = nullptr; static int* g_arrived_dev = nullptr;
static int g_blocks = 0, g_smem = 0, g_device_sms = 0;

extern "C" int kh_emu_init(int target_sms) {
    int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    if (cudaDeviceGetAttribute(&g_device_sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return -2;
    if (target_sms <= 0 || target_sms > g_device_sms) return -3;
    if (cudaDeviceGetAttribute(&g_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return -4;
    if (cudaFuncSetAttribute(kh_occupy, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem) != cudaSuccess) return -5;
    if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) return -6;
    if (cudaHostAlloc((void**)&g_stop, sizeof(int), cudaHostAllocMapped) != cudaSuccess) return -7;
    if (cudaHostAlloc((void**)&g_arrived, sizeof(int), cudaHostAllocMapped) != cudaSuccess) return -8;
    cudaHostGetDevicePointer((void**)&g_stop_dev, (void*)g_stop, 0);
    cudaHostGetDevicePointer((void**)&g_arrived_dev, (void*)g_arrived, 0);
    g_blocks = g_device_sms - target_sms;
    return g_device_sms;
}

// 启动占位 CTA 并等它们全部驻留。返回驻留数（= g_blocks 表示成功），超时返回实际到达数。
extern "C" int kh_emu_arm(long long hold_ms, long long wait_us) {
    if (g_blocks <= 0) return 0;
    *g_stop = 0; *g_arrived = 0;
    kh_occupy<<<g_blocks, 1024, g_smem, g_stream>>>(g_stop_dev, g_arrived_dev, (unsigned long long)hold_ms * 1000000ull);
    if (cudaGetLastError() != cudaSuccess) return -1;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(wait_us);
    while (std::chrono::steady_clock::now() < deadline) {
        if (*g_arrived >= g_blocks) return g_blocks;
    }
    return *g_arrived;
}

extern "C" void kh_emu_release(void) { if (g_stop) *g_stop = 1; }

extern "C" int kh_emu_wait(void) { return g_stream ? (int)cudaStreamSynchronize(g_stream) : 0; }

// 自检：占位状态下，4×SM 个 CTA 实际落在多少个不同的 SM 上。
extern "C" int kh_emu_probe(int arm, long long hold_ms) {
    int n = g_device_sms * 4; unsigned* seen = nullptr;
    if (cudaMallocManaged(&seen, n * sizeof(unsigned)) != cudaSuccess) return -1;
    for (int i = 0; i < n; ++i) seen[i] = 0xffffffffu;
    if (arm && kh_emu_arm(hold_ms, 2000000) < g_blocks) { cudaFree(seen); return -2; }
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    kh_probe<<<n, 32, 0, s>>>(seen);
    cudaStreamSynchronize(s); cudaStreamDestroy(s);
    if (arm) { kh_emu_release(); kh_emu_wait(); }
    unsigned char used[1024] = {0}; int distinct = 0;
    for (int i = 0; i < n; ++i) if (seen[i] < 1024 && !used[seen[i]]) { used[seen[i]] = 1; ++distinct; }
    cudaFree(seen);
    return distinct;
}

// 拷贝带宽（GB/s），用来比较模拟前后每 SM 能拉到的带宽。
extern "C" double kh_emu_copy_gbs(size_t bytes, int arm, long long hold_ms) {
    size_t n = bytes / 16; float4 *a, *b;
    if (cudaMalloc(&a, n * 16) != cudaSuccess || cudaMalloc(&b, n * 16) != cudaSuccess) return -1;
    cudaMemset(a, 0, n * 16);
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    int grid = g_device_sms * 8;
    kh_copy<<<grid, 512, 0, s>>>(a, b, n); cudaStreamSynchronize(s);
    float best = 1e30f;
    for (int it = 0; it < 10; ++it) {
        if (arm && kh_emu_arm(hold_ms, 2000000) < g_blocks) { best = -1; break; }
        cudaEventRecord(e0, s); kh_copy<<<grid, 512, 0, s>>>(a, b, n); cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        if (arm) { kh_emu_release(); kh_emu_wait(); }
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
    }
    cudaFree(a); cudaFree(b); cudaStreamDestroy(s);
    return best > 0 ? (2.0 * n * 16) / (best * 1e-3) / 1e9 : -1;
}
"""

# 编译时 -include：让 SM 数查询返回模拟值（只影响本地/租卡的编译产物）
HEADER = r"""
#pragma once
#include <cuda_runtime.h>
#include <stdlib.h>
static inline int kh_emu_sms_(void) { const char* s = getenv("HARNESS_EMULATE_SMS"); return s ? atoi(s) : 0; }
static inline cudaError_t kh_cudaDeviceGetAttribute_(int* v, cudaDeviceAttr a, int d) {
    cudaError_t e = cudaDeviceGetAttribute(v, a, d);
    int n = kh_emu_sms_();
    if (e == cudaSuccess && a == cudaDevAttrMultiProcessorCount && n > 0 && n < *v) *v = n;
    return e;
}
static inline cudaError_t kh_cudaGetDeviceProperties_(cudaDeviceProp* p, int d) {
    cudaError_t e = cudaGetDeviceProperties(p, d);
    int n = kh_emu_sms_();
    if (e == cudaSuccess && n > 0 && n < p->multiProcessorCount) p->multiProcessorCount = n;
    return e;
}
#undef cudaDeviceGetAttribute
#undef cudaGetDeviceProperties
#define cudaDeviceGetAttribute kh_cudaDeviceGetAttribute_
#define cudaGetDeviceProperties kh_cudaGetDeviceProperties_
"""


def target_sms() -> int:
    try:
        return int(os.getenv("HARNESS_EMULATE_SMS", "0") or 0)
    except ValueError:
        return 0


def cache_dir() -> Path:
    return Path(os.getenv("HARNESS_EMU_CACHE", Path.home() / ".cache" / "kernel-harness" / "emu"))


def header_path() -> Path:
    """写出 h20_emu.h（内容变了文件名跟着变，编译缓存不会误用旧产物）。"""
    digest = hashlib.sha256(HEADER.encode()).hexdigest()[:12]
    path = cache_dir() / f"h20_emu_{digest}.h"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(HEADER)
    return path


def nvcc_flags() -> list[str]:
    """build_cuda 追加的编译参数。没开模拟时为空，编译产物与平台一致。"""
    if target_sms() <= 0:
        return []
    return ["-include", str(header_path()), f"-DKH_EMULATE_SMS={target_sms()}"]


def _library(arch: str) -> ctypes.CDLL:
    digest = hashlib.sha256((CU_SOURCE + arch).encode()).hexdigest()[:12]
    lib = cache_dir() / f"emu_{digest}.so"
    if not lib.exists():
        src = lib.with_suffix(".cu")
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text(CU_SOURCE)
        proc = subprocess.run(["nvcc", "-O2", f"-arch={arch}", "-Xcompiler", "-fPIC", "-shared", "-o", str(lib), str(src)],
                              capture_output=True, text=True, timeout=300)
        if proc.returncode:
            raise RuntimeError("编译占位 kernel 失败：" + (proc.stderr or proc.stdout)[-800:])
    so = ctypes.CDLL(str(lib))
    so.kh_emu_init.argtypes = [ctypes.c_int]
    so.kh_emu_arm.argtypes = [ctypes.c_longlong, ctypes.c_longlong]
    so.kh_emu_probe.argtypes = [ctypes.c_int, ctypes.c_longlong]
    so.kh_emu_copy_gbs.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.c_longlong]
    so.kh_emu_copy_gbs.restype = ctypes.c_double
    return so


class H20Emu:
    """每次计时前 arm()，计时结束后 release()。arm() 返回前占位 CTA 已全部驻留。"""

    def __init__(self, sms: int | None = None, arch: str | None = None):
        self.sms = sms or target_sms()
        self.hold_ms = int(os.getenv("HARNESS_EMU_HOLD_MS", "2000"))
        if arch is None and not os.getenv("HARNESS_EMU_ARCH"):
            try:
                import torch
                major, minor = torch.cuda.get_device_capability()
                arch = f"sm_{major}{minor}"
            except Exception:  # noqa: BLE001
                arch = None
        self.lib = _library(arch or os.getenv("HARNESS_EMU_ARCH", "sm_90"))
        self.device_sms = self.lib.kh_emu_init(self.sms)
        if self.device_sms < 0:
            raise RuntimeError(f"占位 kernel 初始化失败（{self.device_sms}）：目标 {self.sms} SM 可能超过本卡 SM 数")
        self.blocks = self.device_sms - self.sms

    def arm(self) -> None:
        if self.blocks <= 0:
            return
        got = self.lib.kh_emu_arm(self.hold_ms, int(os.getenv("HARNESS_EMU_WAIT_US", "200000")))
        if got < self.blocks:
            self.release()
            raise RuntimeError(f"占位 kernel 只驻留了 {got}/{self.blocks} 个 SM（上一个 kernel 没跑完或资源不够）")

    def release(self) -> None:
        if self.blocks > 0:
            self.lib.kh_emu_release()
            self.lib.kh_emu_wait()

    def check(self) -> dict:
        """自检：模拟状态下 kernel 实际能用的 SM 数（必须等于目标），以及拷贝带宽前后对比。"""
        free = self.lib.kh_emu_probe(0, self.hold_ms)
        used = self.lib.kh_emu_probe(1, self.hold_ms)
        size = int(os.getenv("HARNESS_EMU_COPY_MB", "512")) * 2 ** 20
        full_bw = self.lib.kh_emu_copy_gbs(size, 0, self.hold_ms)
        emu_bw = self.lib.kh_emu_copy_gbs(size, 1, self.hold_ms)
        return {"device_sms": self.device_sms, "target_sms": self.sms, "sms_without_emulation": free,
                "sms_with_emulation": used, "ok": used == self.sms,
                "copy_gbs_full": round(full_bw, 1), "copy_gbs_emulated": round(emu_bw, 1),
                "gbs_per_sm_emulated": round(emu_bw / self.sms, 1) if emu_bw > 0 else None,
                "header": str(header_path())}


_EMU: H20Emu | None = None


def get() -> H20Emu | None:
    """bench() 用：没开模拟时返回 None。进程内只初始化一次。"""
    global _EMU
    if target_sms() <= 0:
        return None
    if _EMU is None:
        _EMU = H20Emu()
    return _EMU


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(description="H100/H200 上模拟 H20 的 78 个 SM：自检")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sms", type=int, default=None)
    a = ap.parse_args(argv)
    os.environ.setdefault("HARNESS_EMULATE_SMS", str(a.sms or 78))
    try:
        import torch  # noqa: F401 —— 让 CUDA 上下文与 harness.local 一致（torch 先初始化主上下文）
        torch.cuda.init()
    except Exception:  # noqa: BLE001
        pass
    print(json.dumps(H20Emu(a.sms).check(), ensure_ascii=False))


if __name__ == "__main__":
    main()
