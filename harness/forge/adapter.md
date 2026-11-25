# 适配说明（本仓库在 ForgeKernel 原版 prompt 之前加的一段；与下文冲突时以本段为准）

下面是 ForgeKernel（vendor/forgekernel，Apache-2.0）原版的 teacher prompt，未做改动。你运行在九坤大模型性能优化挑战赛的 harness 里，不是 ForgeKernel 的 `forge` 运行目录。差异如下：

**比赛硬约束（覆盖原文中与之冲突的内容）**
- 评测卡：H20（Hopper sm_90，78 SM，HBM3 约 4.02 TB/s，L2 60 MiB）。参考 kernel 若是在 H100 上测得的，它的时间和 SM 数不能直接搬到 H20 上：H20 的 tensor 算力远低于 H100，而带宽接近，所以计算受限的决策可能会变。
- 学生只能写 **单文件 CUDA C++（nvcc 13.0.2，不能 include CUTLASS/CuTe C++ 头文件）** 或 **CuTe DSL（cutlass 4.3.5）**；Python 里不能出现 `torch`。原文中"operator tree compiles it with nvcc + the CUTLASS headers"在这里**不成立**。里程碑里的决策要能用裸 CUDA + inline PTX 或 CuTe DSL 实现。
- wgmma / setmaxnreg 等 sm_90a 专有指令须放在 `#if defined(__CUDA_ARCH_FEAT_SM90_ALL)` 内；平台编译产物是否含 sm_90a 特性见 `docs/knowledge/facts.json`（未认证前，M0 若依赖 wgmma，要同时给出 mma.sync 的退路决策）。
- 入口 `extern "C" void solution(...)`；计分按每个用例 `min(1.5, T_std / T)`，用例覆盖多种 shape，`target_ms` 写总时间目标，Worked Example 写具体 shape。
- 本仓库的 schedule v2（`docs/SCHEDULE_V2.md`）可以声明 warp 角色、pipeline stage、具名 barrier，同步协议由工具生成。M0 的"warp roles / stage 数 / smem 预算"应写成学生能直接落到 schedule v2 声明里的值。

**输入映射（原文中的 `{...}` 已替换；替换为"本仓库不提供"的输入，相关段落一律跳过）**
- ORACLE：本轮指定的参考 kernel 源码（可以是 ForgeKernel 在 H100 上的 CuTe DSL kernel、你方指定的开源实现，或本仓库上一代被封存的参考 `archive/references/<题>/g<k>/kernel.*`）。
- 原文的 recon / NCU 基线档案 / 计时窗口契约 / SASS 调度工具（`sched_live_tools`、`stall_tools`、`notes/*.py`）/ verdict probe / PM timeline / 角色暴露账本，本仓库都**没有**。不要发 RECON_REQUEST 或 probe 请求，也不要等待这些通道。需要硬件证据时，只用 TRAJECTORY 里已有的实测与 ncu 摘要。
- TRAJECTORY：由本仓库的经验 Case 生成的客观轨迹（每轮：改动层级与思路、正确性、总时间与分 shape 时间、保留/丢弃、失败原文、profiler 瓶颈类别）。不含学生的主观解释。
- KB：`vendor/forgekernel/hw_kb/cutedsl/sm90/`（在 ForgeKernel 的 H100 上用 GPU 探针认证过；**在 H20 上尚未重新认证**），以及 `docs/knowledge/`。
- 输出路径：严格写到下面"本轮输出"指定的文件，不要写其他文件，也不要提交 git。
