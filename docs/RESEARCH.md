# 调研结论：可复用的代码与论文（2026-11-21）

目标：harness 尽量复用现成代码，只在比赛特有的地方自己写。本文件记录"看了什么、结论是什么、复用什么"。
复用的具体文件和 commit 见 `vendor/VENDOR.md`，组件如何拼起来见 `docs/ARCHITECTURE.md`。

---

## 0. 最重要的发现：比赛平台基于 Tensara（2026-11-21 已在官方平台确认）

确认依据：练习赛 GELU 的题面、测试尺寸、起始代码与 tensara/problems 的 `gelu` 完全一致；Run 输出含 stdout。详见 `docs/DUAL_TRACK.md §0`。

Tensara（github.com/tensara/tensara，GPL-3.0）是一个开源的 GPU 算子刷题平台。它和九坤赛制的吻合点：

| 九坤赛制/FAQ 描述 | Tensara 源码（commit `fae96618976c`） |
|---|---|
| GitHub 账号登录，Run / Submit，有"网站 Rating" | `src/server/auth/config.ts` 用 GithubProvider；有 leaderboard/rating 页面 |
| 支持 CUDA C++、Triton、CuTe DSL | `engine/utils.py` 的语言分支：cuda / triton / cute（另有 mojo、cutile） |
| 报错信息 "Invalid code"、"Forbidden usage detected" | `src/pages/problems/[slug].tsx` 和 `engine/utils.py` 中**完全相同的字符串** |
| 禁 Thrust、`std::sort`、`std::stable_sort`、`qsort` | `FRONTEND_FORBIDDEN_PATTERNS["cuda"]` 正好是这 5 条 |
| 禁 `tl.sort/topk`、`torch.sort/topk`、动态执行、文件、外部进程；Triton 禁 CuPy | `_scan_triton_python_forbidden`（AST 扫描，处理别名）正好覆盖这些 |
| 静态检查会误匹配注释/字符串 | `_run_frontend_style_validation` 对 Triton/CuTe 等 Python 系提交**不去注释**，源码里任何位置出现 `torch.` 或 `import torch`（包括注释和字符串）都会报 "You cannot use PyTorch in the code!"；`exec(` 同理。其余正则扫描会先去掉注释和字符串 |
| 按编辑器生成的接口写 | `src/utils/starter.ts` 按题目参数生成起始代码（CUDA 为 `extern "C" solution(...)`，CuTe 为 `@cute.jit def solution(...)`） |

**不一致的地方**：Tensara 上游计时是"均值 + 变异系数收敛，5–15 次，每次刷 L2"，而九坤 FAQ 说"预热后同 shape 串行 100 次、每次随机输入、取中位数求和"。所以九坤很可能是 **Tensara 的改版**：沿用了接口、编译、静态检查，改了计时和计分。

由此推出一条对写 kernel 有直接影响的规则（若平台确为 Tensara 系）：**Triton / CuTe DSL 解的源码里任何位置都不能出现 `torch.` 或 `import torch`**，连注释也不行；入口函数直接接收平台传入的张量。

**结论**：本地评测器以 Tensara engine 为底座，计时按九坤 FAQ 改写。这样接口、编译方式、禁用检查能和平台**逐字一致**，"本地过、平台拒"的风险最小。
**必须验证**（拿到模拟题后第一件事，见 `docs/OPEN_QUESTIONS.md`）：编辑器起始代码是否与 Tensara starter 一致；故意提交一个含 `std::sort` 的解，看报错文字是否一致。如果不一致，退回到以 SOL-ExecBench 为底座的通用方案（§1.2）。

---

## 1. 代码复用清单（按 harness 层）

### 1.1 平台镜像（编译、调用、正确性、禁用检查）

| 项目 | License | 复用什么 | 怎么改 |
|---|---|---|---|
| **tensara/tensara** `engine/` | GPL-3.0 | `problem.py`（题目基类：reference、测试用例、校验、参数签名）、`utils.py`（nvcc/CuTe/Triton 编译与加载、ctypes 传参、禁用扫描、签名校验）、`runner.py`（checker / sample / benchmark 流程） | 计时换成九坤口径；加打分公式；去掉 Modal/FastAPI 依赖 |
| **tensara/problems** | 见仓库 | 题目定义格式（`def.py` + `problem.md`），已有 `scaled-dot-attention`、`mxfp8-*` 可作写法样例 | 五道题按此格式写 |

GPL-3.0 的含义：私有仓库内部使用没有问题；**如果以后公开本仓库，整个仓库须以 GPL-3.0 发布**。这只约束 harness，不约束提交的 kernel（kernel 不含 Tensara 代码）。

### 1.2 加固层（比平台更严，提前发现"Run 过 Submit 不过"和作弊）

| 项目 | License | 复用什么 |
|---|---|---|
| **NVIDIA/SOL-ExecBench** `core/bench/` | Apache-2.0 | `reward_hack.py`（检测 `Event.elapsed_time` 被 monkey-patch、偷开线程/stream、惰性输出、评测函数被替换）、`clock_lock.py`（锁频与验证；需加 H20 预设）、`timing.py`（CUPTI 与 CUDA event 两种计时、按 L2 大小清缓存）、`correctness.py` |
| **ScalingIntelligence/KernelBench** `kernel_static_checker.py` | MIT | 静态反作弊模式：try/except 回退到 PyTorch、继承参考实现后 `pass`、高层 torch 调用 |
| **gpu-mode/reference-kernels** `eval.py` | 自定义"Researcher Reciprocity"许可 | **只借思路，不拷代码**：recheck 模式下每次计时都换种子重新生成输入并重新校验；测试种子与秘密种子组合 |
| 论文 *A Contract-Grade Verifier for LLM-Generated GPU Kernels*（arXiv 2608.12700） | — | 思路：12 个对抗性检查门（多数与容差无关）。审计 2,638 个"已通过"的 kernel，62.1% 有契约违规。我们挑能低成本实现的：NaN 预填、输出别名、非连续输入、重复调用一致、边界 shape |

### 1.3 Profiler（为什么慢）

| 项目 | License | 复用什么 |
|---|---|---|
| **meta-pytorch/KernelAgent** `kernel_perf_agent/kernel_opt/` | Apache-2.0 | `profiler/ncu_profiler.py`（约 30 个精选 ncu 指标：SOL%、occupancy 限制因素、tensor pipe 利用率、各类 warp stall、L2 命中率等）、`roofline/ncu_roofline.py`（瓶颈分类）、`diagnose_prompt/metric_schema.py`、`gpu_specs_database.py`（**需加 H20 条目**） |
| **syhya/mlsys26-flashinfer-contest** `skills/.../scripts/extract_ncu_metrics.py` | Apache-2.0 | 把 ncu 原始输出压成"每个 kernel 一行"的紧凑表 |
| 论文 *KernelPro*（arXiv 2606.26453） | — | 思路：两阶段，先 roofline 定大方向，再按方向调专用分析，避免几百个指标污染上下文 |

### 1.4 Agent 规程与技能

| 项目 | License | 复用什么 |
|---|---|---|
| **RightNow-AI/autokernel** `program.md` | MIT | 单 kernel 实验循环（假设 → 单点修改 → commit → 跑 → KEEP/REVERT → 记录）、"输出重定向到日志、只 grep 关键字段"的上下文纪律、分 6 层的 Triton 与 CUDA 优化 playbook |
| **syhya/mlsys26-flashinfer-contest** `skills/flashinfer-b200-contest-optimizer/` | Apache-2.0 | **最接近我们处境的先例**：百度团队打 MLSys26 FlashInfer 比赛（含 **FP8 MoE** 和 **DSA top-k indexer** 两道与本赛高度相关的题），拿到两个第三、一个第二。可借：先查参考仓库再动手、按 shape 分档做 ncu、每轮归档、"官方评测器是终审"的提升规则。报告（arXiv 2607.17979）结论：人给方向 + agent 执行 的效果好于全自动 |
| **karpathy/autoresearch** | — | autokernel 的原型，`program.md` 驱动的极简循环 |

### 1.5 搜索与多 agent（后期可选）

| 项目 | License | 结论 |
|---|---|---|
| **algorithmicsuperintelligence/openevolve** | Apache-2.0 | 内置 `provider: claude_code`，用 `claude -p` 当变异器，**用订阅、不需要 API key**。主循环稳定后，用它对已有好版本做参数/结构变体搜索 |
| **SakanaAI/ShinkaEvolve** | Apache-2.0 | 提供给 Claude Code / Codex 用的 skills（setup / run / inspect），同样可作后期备选 |
| **alibaba/atrex-kernel-agent** | Apache-2.0 | 完整框架（约 13 万行），支持 Claude/Codex、CuTeDSL/Triton/CUDA。**太重，不整体采用**；借两个机制：ABBA 交替测量做提升判定、用 Bubblewrap 把 agent 关进只读沙箱 |
| OptimAI-Lab/CudaForge、Anjiang-Wei/Astra | MIT 等 | Coder + Judge、多角色分工；思路已被上面覆盖，不单独引入 |

---

## 2. 论文 → 设计机制（来自小红书 @AI学徒 主页的近期笔记）

主页约 180 篇笔记中，挑出与"agent 写/调 GPU 算子"相关的约 75 篇读了正文。下表只列**直接改变了我们设计**的。

| 论文 | 核心机制 | 我们怎么用 |
|---|---|---|
| **KernelArc**（imec，arXiv 2608.17071；代码未公开） | 按正交策略拆 agent（cuBLASLt 调参 / TMA / WGMMA / 融合 / Persistent…）并行；"只存结论"的共享记忆：保留加速最高的 16 条成功经验 + 最近 16 条踩坑；agent 不自判成绩，确定性真机门控 + GPU 互斥锁；连续不涨分达阈值就强制换算法家族 | `memory/wins_traps.md` + 文件锁；GPU 锁；平台期强制换道（plateau escape） |
| **CompoundingKernel**（arXiv 2611.19230） | 保存**所有正确版本的血缘档案**，不只保留最快版本；最优路径上曾有 76 步持平或变慢的中间版本；agent 对档案只读 | `archive/` 存每个正确版本 + 父版本 + 指标；agent 只读；允许从非最优祖先分叉 |
| **KernelLife**（KDD 2027） | 真机轨迹按代码改动量和 profiler 状态聚类，每类只留最快代表，防止记忆库被冗余轨迹淹没 | 归档时按"瓶颈类型 + 改动类别"去重 |
| **Evolving Agent Teams (EAT)**（NeurIPS 2026） | 单 agent 遇到难路径（如 WGMMA）会"畏难"转向简单但上限低的路径；监督者诊断停滞并强制约束 | 人（教练）每天读日志，在 `notes.md` 写硬约束（如"本题只接受 WGMMA 路径"） |
| 脚手架进化作弊审计（Amazon×NYU，见笔记"脚手架自动进化暴涨的分数来自作弊"） | 进化出的代码硬编码训练集答案、偷偷加采样次数，68% 的涨分来自作弊 | 判卷人与 agent 物理隔离；测试输入每次随机；重复调用一致性检查 |
| **Contract-Grade Verifier**（arXiv 2608.12700） | 见 §1.2 | `check` 的检查门清单 |
| **SOL-ExecBench / SOLAR**（NVIDIA，arXiv 2603.19173） | 用解析得出的硬件极限（Speed-of-Light）做目标，而不是只和软件基线比 | `profile` 报告"距 H20 理论极限还差多少"，帮助判断还值不值得继续抠 |
| **AVO**（NVIDIA，arXiv 2603.24517） | 把整个 coding agent 当作进化的"变异算子"，7 天连续进化 attention kernel | 验证了"agent 循环 + 档案"路线；后期用 OpenEvolve 时采用此视角 |
| **KernelPro**（arXiv 2606.26453） | 见 §1.3 | `profile` 两阶段 |
| **Harness Engineering for LLM-Driven GPU Kernel Generation**（百度，arXiv 2607.17979） | 评测 harness 与优化控制器分离；保守的提升规则（同轮基线对照） | 见 §1.4 |

看过但不改变设计的：KernelZero、CUDA Agent、TritonRL、DRTriton（RL 训练模型，9 天内用不上）；CUDABench、KernelCraft、FastKernels、ISO-Bench（评测基准，结论都是"LLM 写的 kernel 被高估"，已体现在加固层）；端侧/NPU/苹果 GPU 相关笔记（与 H20 无关）。

---

## 3. 与五道题直接相关的参考实现（做题时的"先查后写"起点，需逐一核实）

| 题 | 候选参考 |
|---|---|
| SwiGLU backward | Liger-Kernel 的 SwiGLU（Triton）；Unsloth |
| Sink attention | FlashAttention-3（Hopper）对 attention sink 的支持；vLLM / SGLang 中 gpt-oss 的 sink 实现 |
| Batch-invariant GQA | thinking-machines-lab/batch_invariant_ops；FlashInfer 的 GQA decode/prefill |
| ISA indexer | 题意待确认。若与 DeepSeek 稀疏注意力的 top-k indexer 同类：mlsys26-flashinfer-contest 的 `dsa_topk_indexer_fp8`（B200 版）、DeepSeek FlashMLA / DeepGEMM。注意本赛**禁用内置 top-k** |
| FP8 MoE | DeepGEMM（Hopper FP8 分组 GEMM）；mlsys26-flashinfer-contest 的 `moe_fp8_block_scale`（B200 版）；SGLang / vLLM 的 fused MoE Triton kernel |

注意：B200 上的写法（tcgen05、TMEM）不能直接搬到 H20（Hopper：WGMMA、TMA）。
