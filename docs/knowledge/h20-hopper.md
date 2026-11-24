# H20（比赛评测卡）规格

## 实测（2026-11-21，在官方平台用 Run + printf 探针读出）

| 项 | 值 | 来源 |
|---|---|---|
| 名称 / 架构 | NVIDIA H20，compute capability 9.0（Hopper，sm_90） | `cudaGetDeviceProperties` |
| SM 数 | **78** | 同上 |
| SM 时钟 | 1,980,000 kHz（1.98 GHz，未锁频时的上限值） | `cudaDevAttrClockRate` |
| 显存 | HBM3，位宽 6144 bit，时钟 2,619,000 kHz，容量约 95 GiB | 同上 |
| 理论带宽 | 2 × 2.619 GHz × 6144 / 8 ≈ **4.02 TB/s** | 推算 |
| L2 | **60 MiB**（62,914,560 B）；可持久化上限 37.5 MiB | 同上 |
| 共享内存 | 每 SM 228 KiB；单 block opt-in 上限 227 KiB | 同上 |
| 寄存器 | 每 SM 65,536 个 | 同上 |
| 每 SM 最大线程 | 2048 | 同上 |
| CUDA runtime / driver | 13.0 / 13.0 | `cudaRuntimeGetVersion` |

## 官方规格（待核对，用于 roofline 拐点）

H20 的 tensor core 峰值被大幅削减（相对 H100），带宽却不低，所以**很多在 H100 上是计算受限的 kernel，在 H20 上依然计算受限，且拐点更低**。具体峰值（BF16/FP8/TF32/FP32）以 NVIDIA 官方数据为准，实现 profile 前查证后填入，不要凭记忆。

## 编译器行为（2026-11-24 本地实测，nvcc 13.0.88 与 13.5）

- `nvcc -arch=sm_90a` 会生成 sm_90a cubin，**同时**生成 compute_90 PTX 并交给 ptxas。wgmma、setmaxnreg 等 sm_90a 专有指令在 compute_90 上不合法，裸写会导致整个文件编译失败。必须放在 `#if defined(__CUDA_ARCH_FEAT_SM90_ALL)` 内（规则 `sm90a-asm-unguarded`）。
- TMA（`cp.async.bulk.tensor`）和 mbarrier 在 compute_90 上合法，不需要 guard。
- 平台的具体编译选项未知。如果平台用 `-arch=sm_90` 编译，guard 内的 wgmma 会被跳过，结果是错的而不是编译失败。需要在 Run 里探测 `__CUDA_ARCH_FEAT_SM90_ALL`（见 gemm-relu notes「待人类确认」）。

## 由实测得出的直接结论

- 逐元素类题（GELU 等）总搬运量 / 4.02 TB/s 就是理论下限。练习赛 GELU：5 个用例共搬运约 1.376 GB → 下限约 342 μs；平台标程 383 μs；榜首约 430 μs。即**所有队都在带宽墙上，这类题拉不开差距**。
- 拉开差距的是计算密集题（练习赛 GEMM+Bias+ReLU：榜首 1154 分，我们 709 分）。正式赛的 ISA indexer、FP8 MoE（基础分 1500）应优先投入。
