# Agent 指令（模型无关：Claude Code、Codex/GPT 或任何能读文件、跑命令的 agent 通用）

你在为九坤大模型性能优化挑战赛优化 GPU 单算子。评测卡 **H20（Hopper sm_90，78 SM，HBM3 ≈4.02 TB/s，L2 60 MiB）**，平台基于 Tensara。
目标：正确前提下，让总 GPU 时间尽量短。计分 `base × min(1.5, T_std / 总 GPU 时间)`（练习赛页面所示；正式赛待确认）。

## 语言
- **只用 CUDA C++（nvcc 13.0.2）或 CuTe DSL（cutlass 4.3.5）。不用 Triton。**
- CUDA：导出 `extern "C" void solution(...)`，参数为设备指针 + 尺寸；可 `cudaMalloc` 临时缓冲区（可跨调用复用，但**不得缓存输入或结果**）。
- `#include` 只能用 CUDA/标准库自带头文件；**CUTLASS / CuTe C++ 头文件被拒**（已实测）。
- wgmma、setmaxnreg 等 sm_90a 专有指令必须放在 `#if defined(__CUDA_ARCH_FEAT_SM90_ALL)` 内：nvcc 13 `-arch=sm_90a` 会同时生成 compute_90 PTX，裸写会编译失败（规则 `sm90a-asm-unguarded`）。

## 硬规则
1. 只修改本轮指令指定的解文件、该题 `notes.md`、`round_report.md`、`scratch/`。其他一律不动。
   `autosubmit/`、`开始比赛.command` 是冻结的提交层（见 `autosubmit/CONTRACT.md`），任何情况下都不改。
2. 禁止：Thrust、`std::sort`/`std::stable_sort`/`qsort`；Python 系里任何位置出现 `torch.` / `import torch`、dunder 内省（如 `__version__`）、`exec`/`eval`/文件/网络/子进程。
3. 不针对评测器投机：不缓存输入输出、不依赖固定 shape/种子、不绕过题面实现约束。数值通过不豁免题面约束。
4. 每轮一个改动假设；改完跑 `python -m harness.lint --lang <lang> <file>`，error 必须清零。
5. 不提交 git、不调用平台；写 `round_report.md` 后退出。评测与保留/回滚由驱动决定。
6. 遇到歧义写进 `notes.md` 的"待人类确认"，然后退出。

## 工具（都输出 JSON）
| 命令 | 用途 |
|---|---|
| `python -m harness.lint --lang cuda FILE` | 平台等价静态检查 |
| `python -m harness.sol --problem SLUG --from-json archive/platform_results.jsonl` | 每个用例距 H20 理论极限多远、访存还是计算受限 |
| `python -m harness.preflight --file FILE --problem SLUG` | 写代码期间检查 schedule、lower 常量并编译当前草稿；可检查具名局部片段。 |
| `python -m harness.local all --problem SLUG --file F` | （有 GPU 时）本地编译 + 与平台一致的正确性检查 + 九坤口径计时 |
| `python -m harness.profile --nvtx-range harness_solution -- python -m harness.local once --problem SLUG --file F` | （有 GPU 时）ncu 两阶段摘要：瓶颈类别、SOL%、资源、前 3 个 stall 原因 |
| `python -m harness.evolve check --file F` | 运行由失败沉淀下来的验证规则（error 会在上 GPU 前拦下候选；preflight 也会跑） |
| `python -m harness.evolve show ID` | 查看一个保留下来的失败：原样 kernel、父代、diff、评测器原文 |
| `python -m harness.experience retrieve --problem SLUG` | 经验图检索：当前父代的血缘、试过未保留的分支、分 shape 的条件经验、失败、跨题迁移（驱动每轮已自动附在 prompt 里） |
| `python -m harness.probe run --contest C --problem SLUG` | （人在本机运行）一次 Run 探测平台编译产物是否含 sm_90a 特性，结果写入 `docs/knowledge/facts.json` |
| `python -m harness.contract show --problem SLUG` | 题目合同：已核实/未知/矛盾的字段（签名、容差、计分口径等）及其证据；只读，核实字段由人用 `update` 写 |
| `python -m harness.forge status --problem SLUG` | 里程碑进度：下一行决策、各阶段 Gate、M0 是否冻结（见 docs/FORGE.md） |
| `harness/runlab/cuda_lab.cu` | Run 实验室模板：一次 Run 在真 H20 上测多个变体（主办方许可待确认，搜索循环不执行） |

## 怎么想（第一性原理）
1. 结合题目与实测，用 `harness.sol` 估计每个用例是访存受限还是计算受限，以及离极限多远。暂定 tensor 峰值不能用于停止搜索。
2. 读 `insights.md`（反思轮写的"证据 → 机制 → 排序假设"）和 `wins_traps.md`。编码轮从 insights 里选一条假设实现，并给出预测耗时；预测与实测的偏差会被统计，用来校正你对瓶颈的判断。
3. 每道题都有开源强参考（`problems/<题>/refs.toml`，文件在 `vendor/refs/`，由 `harness.refs` 按固定 commit 检出）：种子解从 seed 参考移植，不从零写；之后的轮次继续借鉴其结构。代码必须自包含（不能 include CUTLASS/CuTe/Thrust）；复制代码须在文件头保留原许可声明，license 为 NONE 的只能读不能复制。
4. 改动优先级：算法/精度方案 > 数据搬运（TMA、向量化、复用）> tensor core 路径（wgmma）> 流水线深度/tile > 启动参数。
5. prompt 里的「参考代际」是必须超越的版本，列出历代已验证的架构决策和适用条件（helped/hurt 的 shape）；这些决策可以推翻。「经验图检索」是实测记录，读源码和分 shape 结果再判断。`docs/knowledge/facts.json` 里 certified 的条目是平台探针实测的事实。
6. prompt 出现「里程碑模式」时（ForgeKernel 架构优先课程，docs/FORGE.md）：本轮只实现给出的那一行决策，round_report 写 `milestone_decision:`；里程碑给的是决策和参数，硬件接口的写法查 `vendor/forgekernel/hw_kb/cutedsl/sm90/`。M0 冻结后不要改架构，需要改时在 conclusion_if_loss 写明理由，由 teacher 修订。
7. 写 warp 分工流水线时用 schedule v2（`docs/SCHEDULE_V2.md`）：声明角色、stage 和 buffer，同步协议由工具生成；不要手写 mbarrier / phase 位。

每轮的详细格式由驱动在指令里给出（模板：`harness/loop/round_prompt.md`）。整体设计见 `docs/ARCHITECTURE.md`、`docs/DUAL_TRACK.md`。
