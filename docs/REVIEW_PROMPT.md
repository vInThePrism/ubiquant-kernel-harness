# 交叉评审与改进任务：GPU 算子优化比赛的 agent harness

你是一名资深 AI Infra / GPU kernel 工程师，同时熟悉 LLM agent 系统设计。请评审并改进下面这个仓库，让它能在比赛中稳定地自动搜索出高分 kernel。

**仓库**：https://github.com/vInThePrism/ubiquant-kernel-harness （私有；当前分支 `main`）

先通读：`AGENTS.md`、`README.md`、`docs/ARCHITECTURE.md`、`docs/DUAL_TRACK.md`、`docs/RESEARCH.md`、`docs/OPEN_QUESTIONS.md`、`harness/` 下各模块与 `tests/`。

---

## 一、比赛与平台约束（硬约束，已核实的标 ✅，未确认的标 ❓）

**赛事**：九坤投资大模型性能优化挑战赛，初赛为线上单算子优化。
- 初赛时间：北京时间 2026-11-29 10:00–18:00（美国中部时间 11-28 20:00 至 11-29 04:00）✅
- 五道题与基础分：SwiGLU backward 1000、Sink attention 1000、Batch-invariant GQA 1000、ISA indexer 1500、FP8 MoE 1500；单题上限为基础分 × 1.5 ✅
- 题面、shape、精度只在开赛时公布 ✅；每天有练习赛（北京时间 10:00 换 3 道新题，题目来自 Tensara 题库）✅

**平台**：competition.iquestlab.com，基于开源 Tensara（tensara/tensara）改造 ✅
- 登录用队长 GitHub 账号；**只能网页 Run / Submit，没有公开 API** ✅
- **同一账号同时只能有 1 个评测**（Run 与 Submit 共用名额，排队也占用）✅
- 单次评测上限 5 分钟（fp8-moe 示例 10 分钟）、内存 32 GiB、代码 ≤ 524,288 个 JS 字符串单元 ✅
- 无每日提交次数上限，成绩取每题最好一次 ✅
- 正式赛自动化提交是否允许 ❓（FAQ 只说"仅支持页面提交"；目前设计为正式赛每次提交需人工确认）

**评测卡**：NVIDIA H20（Hopper，sm_90）✅ 实测：78 SM、1.98 GHz、HBM3 6144-bit @2619 MHz（≈4.02 TB/s）、L2 60 MiB、每 SM 228 KiB smem、CUDA 13.0。各精度 tensor core 峰值 ❓（需查官方规格；实测 GEMM 推断 TF32 有效吞吐 >100 TFLOPS）。平台不提供 ncu/profiler ✅。

**语言与版本** ✅：CUDA C++（nvcc 13.0.2）、Triton 3.4.0、CuTe DSL（cutlass 4.3.5）。**本项目只用 CUDA C++ 或 CuTe DSL，不用 Triton**（用户要求更贴近底层）。
- CUDA 入口 `extern "C" void solution(...)`，参数为设备指针 + 尺寸；CuTe 为 `@cute.jit def solution(...)`。
- 平台编译目标是 sm_90 还是 sm_90a ❓（决定能否用 wgmma/TMA）

**计时与计分**：
- 每个性能用例：预热后同 shape 串行 100 次、每次随机输入、取中位数，端到端计时（含清零与间隙）✅（FAQ）
- 练习赛页面公式：`base × min(1.5, T_std / 总 GPU 时间)`，T_std 在题页公布 ✅；赛制文档写的是逐用例比值之和 ❓ 正式赛用哪个待确认
- 平台计时噪声约 ±8%（同类代码多次提交 438–476 μs）✅
- 同分按首次达到该总分的服务器接收时间排序 ✅

**代码限制（平台静态检查 + 人工复核）**✅：
- CUDA：禁 Thrust、`std::sort`、`std::stable_sort`、`qsort`；**`#include` 有白名单**，`cutlass/`、`cute/` 头文件被拒
- Python 系（CuTe DSL）：源码任何位置（含注释）出现 `torch.` 或 `import torch` 即拒；禁 dunder 内省（如 `__version__`）、`exec`/`eval`、文件、网络、子进程；禁内置排序 / top-k
- 不得缓存输入或结果、不得依赖固定 shape/种子、不得绕过题面实现约束；晋级队伍代码会被人工复核
- 不推荐自定义 CUDA stream

**正确性**：除 allclose 外，平台可能有附加语义检查。例如练习赛 GEMM+ReLU 要求 ReLU 后**零元素个数与参考完全一致** ✅。由此得出的实测结论：单次 TF32 不过；3 项 hi/lo 拆分若串在一个 tensor core 累加器里也不过（Hopper 累加有截断）；每个 K 块用新累加器、再 fp32 promotion 累加则通过 ✅。

**平台的 Run 会显示 stdout（含 device 端 printf）**✅：可在 `solution()` 里自行 cudaMalloc 真实尺寸缓冲区、给多个变体计时并打印（"Run 实验室"）。这种用法是否被主办方认可 ❓。

---

## 二、用户的需求（设计目标）

1. **最大限度自动化开发与调试**：agent 自动写 kernel、编译、测正确性、测性能、诊断、迭代，人只当"教练"给方向。
2. **跨模型复用**：同一套 harness 能被 Claude Code、Codex/GPT 或其他 CLI agent 驱动。指令只有一份（`AGENTS.md`，`CLAUDE.md` 是它的软链接）；换模型只改 `harness/loop/agents.toml`。
3. **节约 token**：机械的工作全部写成脚本、零 token，包括 ncu 采集与压缩、日志解析、历史汇总、评测、提交、保留/回滚。token 只花在高智力工作上：读精简后的指标做诊断、反思历史、写新 kernel 代码。给模型的上下文只放精选指标，不放原始输出。
4. **双轨搜索**：
   - A 轨：本地租的 Hopper 卡，有 ncu，负责大量生成和筛选；
   - B 轨：只用平台，无 ncu，负责在真 H20 上校准和终选；
   - 两轨共用档案与评测接口；平台名额稀缺，要按价值分配。
5. **ncu 驱动的诊断**：两阶段。先按 SOL% 判断访存受限 / 计算受限 / 利用率不足，再只展开该类的关键指标（stall 原因、occupancy 限制、tensor 管线利用率、L2 命中等）。
6. **基于结果的自进化，而不是机械地换方向乱试**：agent 要读历史结果，解释为什么有效或无效，形成假设再写代码。参考 ReEvo（短期/长期反思）、ShinkaEvolve（meta 洞察草稿）、KernelBlaster（持久知识库、文本梯度）、CompoundingKernel（保留全部正确版本的血缘档案）。
7. **防 reward hacking**：agent 不能自己宣布"变快了"，保留或回滚由 agent 之外的驱动重新测量后决定；判卷代码对 agent 只读；越界改动自动作废。
8. **尽量复用开源代码**：Tensara engine、NVIDIA SOL-ExecBench、meta-pytorch/KernelAgent、ScalingIntelligence/KernelBench、RightNow-AI/autokernel、syhya/mlsys26-flashinfer-contest，见 `docs/RESEARCH.md`、`vendor/VENDOR.md`。

---

## 三、仓库当前状态（请先核实）

| 模块 | 状态 |
|---|---|
| `harness/lint` | 平台等价静态检查，有单测 |
| `harness/local` | 本地编译（nvcc）+ 与 Tensara `verify_result` 一致的检查 + 九坤口径计时 + 给 ncu 用的单次模式。**未在 GPU 上跑过** |
| `harness/profile` | ncu 指标采集 + 两阶段压缩摘要，CSV 解析有单测。**未在真 ncu 上跑过** |
| `harness/platform_exec` | Playwright 驱动平台 Run/Submit 并解析结果页，解析器有单测。**按钮定位与语言切换未在真网站端到端验证** |
| `harness/runlab` | CUDA 版 Run 实验室模板（只做过 clang 语法检查）；Triton 版只打印编译属性 |
| `harness/sol` | H20 理论极限计算；tensor 峰值是暂定值 |
| `harness/loop` | 模型无关驱动：编码轮 / 反思轮、守卫、lint、评测（local / platform / local+platform）、新最优自动 ncu、历史摘要（`digest.py`）、预测偏差、候选源码归档、wins/traps（各 ≤16 条）、停滞强制换路线 |
| `problems/gemm-relu` | 练习题样例：配置、正确的 CUDA 种子解、本地规格 `local.py`、笔记 |
| 设计中未实现 | Tensara engine 的 vendor 引入、SOL-ExecBench 的反作弊与锁频、bwrap 沙箱、ABBA 交替测量、名额调度器、平台与本地耗时的校准 |

用户反馈：仅用平台反馈（B 轨）的自动搜索效果很差。

---

## 四、请你做的事

1. **评审**：对照第一、二节，逐条指出设计和实现中的问题：错误、遗漏、过度设计、不可行或风险高的地方。重点关注：
   - 自进化是否真的能"读结果 → 解释 → 形成假设"，而不是退化成随机尝试？反思轮与编码轮的分工、上下文内容、频率是否合理？
   - 评测与判定在 ±8% 平台噪声下是否可靠？是否需要重复测量、racing 或 ABBA？
   - ncu 指标集和两阶段摘要是否抓住了 Hopper 上最关键的瓶颈信号（例如 wgmma/TMA 相关指标）？
   - 跨模型可用性：agent CLI 的调用参数、权限、超时、失败重试。
   - token 使用：哪些地方还在浪费 token，哪些地方该用 token 却没用。
   - 反作弊与合规：有没有路径能让 agent 绕过判卷或违反赛规。
2. **改进并提交代码**：直接修改仓库，每个改动附测试或可复现的验证步骤。优先顺序：
   1. 让 A 轨（本地 GPU + ncu）端到端可跑：编译、检查、计时、profile、循环；
   2. 让自进化真正生效：反思与编码的上下文和产物；
   3. 评测可靠性；
   4. 再考虑其他。
3. **给出结论**：
   - 列出你改了什么、为什么；
   - 仍未解决的风险；
   - 在比赛前（约 7 天）最值得做的 3 件事。

## 五、约束

- 不要引入 Triton 解法；提交物只能是 CUDA C++ 或 CuTe DSL。
- 不要写任何违反第一节代码限制的东西，包括"能通过静态检查但实际违规"的写法。
- 第三方代码保留原 license 与出处；本仓库含 GPL-3.0 依赖规划，保持私有。
- 不确定的平台行为写进 `docs/OPEN_QUESTIONS.md`，不要猜。
- 改动保持小而可验证；不要重写整个仓库。
