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
- 开发机的 ncu 权限已确认（用户自有租卡）→ `profile` 以 **ncu 为主路径**，torch profiler 只用于列 kernel。
- **注意**：agent 若以独立低权限用户运行，该用户也必须有 ncu 的 perf counter 权限（默认常限制为管理员），否则 `profile` 会在 agent 侧失败。部署时先用 agent 用户实测一次 ncu。
- 若 ncu 调用失败，`profile` 报告 harness 错误（退出码 2），**不静默降级**，避免 agent 在没有硬件指标的情况下盲猜。
