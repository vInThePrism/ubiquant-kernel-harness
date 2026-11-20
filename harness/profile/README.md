# profile — 瓶颈摘要

## 目的
平台没有 profiler，本地 profile 是我们的信息优势。给 agent 的不是原始 ncu 输出（几万 token，会挤掉有用上下文），而是**十几个关键数字 + 一个瓶颈分类**。

## 输出内容
1. **实际启动的 kernel 列表**（torch profiler / nsys）：用来发现隐藏的 PyTorch/cuBLAS 调用、多余的 memset/copy。
2. **ncu 摘要**（若环境有 perf counter 权限）：DRAM 吞吐占峰值%、SM 吞吐占峰值%、occupancy、寄存器/共享内存用量、bank conflict、warp stall 主因、L2 命中率。
3. **roofline 分类**：算术强度 I = FLOPs / 搬运字节；按 **H20 的峰值算力与带宽**算拐点 I* = P / B：
   - I < I* 且 DRAM 吞吐高 → 访存受限
   - I > I* 且 SM 吞吐高 → 计算受限
   - 两者都低 → 利用率不足（launch/同步/发散/冲突）
4. 与 H20 规格的差距提示（本地卡 ≠ H20，绝对百分比仅供参考）。

## 输出
`{"kernels": [...], "metrics": {...}, "bottleneck": "memory|compute|underutilized", "notes": [...]}`

## 备注
容器里 ncu 常因缺少 perf counter 权限不可用；此时退化为 torch profiler + 手算 roofline，并在输出中明确标注"无硬件计数器"。
