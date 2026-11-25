# 基于强参考的优化：ForgeKernel 工作流（`harness/forge` + `vendor/forgekernel`）

## 1. 基础概念

**为什么从强参考出发。** agent 从零摸索一个 attention kernel，最难、也最贵的错误发生在一开始：kernel 怎么拆、tile 多大、warp 怎么分工、寄存器和 smem 怎么分、谁和谁重叠。这些决定一旦错了，后面再怎么调参也只能在错误的结构里打转。如果已经有一个高性能实现（FlashAttention、DeepGEMM，或 ForgeKernel 自己产出的 kernel），它的架构就是现成的答案。ForgeKernel 的做法是把这个答案**提炼成决策**，交给 agent 去实现，而不是让 agent 抄代码。

**三种产物。** ForgeKernel 把知识切成三份（`vendor/forgekernel/docs/design/milestone-distillation.md` §1）：
- **里程碑（milestone，每题一份）**：架构决策、参数和契约，**不含实现代码**。M0 是架构加编排，M1…Mk 只在 M0 的结构内调。每条决策是五元组：Action / Purpose / Trigger / Cost / Depends on。每个阶段有一个 Gate：一条端到端性能线，加一条机制验证线。
- **硬件知识库（hw_kb，跨题共享）**：怎么用 TMA、mbarrier、wgmma、ldmatrix 这些硬件接口，是唯一带代码的产物，每条都要先由 GPU 探针认证。
- **元里程碑（meta_milestone.md）**：怎样把一个参考蒸馏成里程碑的规则。

**两个角色。** teacher（ForgeKernel 叫 arch agent）读参考源码，写里程碑；学生只读里程碑，一次实现一行决策，**看不到参考源码**（泄漏边界 L0）。学生卡住时，teacher 读客观轨迹做诊断，再修订里程碑。M0 通过 Gate 后冻结；只有当测量表明必须换结构才能突破时，teacher 才回头改 M0。

**自进化。** 被保留、并超过上一代的 kernel 成为下一代的参考（本仓库的 `harness/promote`），下一次蒸馏可以直接用它当 ORACLE（`--oracle reference`）。

## 2. 复用了什么、改了什么

| ForgeKernel 部件 | 在本仓库 | 方式 |
|---|---|---|
| 里程碑格式校验、DAG 解析、Gate 解析、target_ms（`milestone.py`） | `harness.forge.validate_milestone` 等 | **原样 import** |
| 补丁后的失效计算（`resume/`） | `compute_resume` 决定哪些已完成决策要重做 | **原样 import** |
| 知识库防泄漏检查（`loop/kb_lint.py`） | `python -m harness.forge kb-lint` | **原样加载** |
| teacher prompt：distill / diagnose / patch / m0_audit（`meta/`） | `harness/forge/prompts.py` 填入本仓库的路径 | **原文不改**，前面加一段适配说明（`harness/forge/adapter.md`） |
| meta_milestone.md、milestones-template.md | teacher 的输入 | 原样 |
| hw_kb/cutedsl/sm90（55 条） | 经验检索的 cold 层，以指针形式注入学生 prompt | 原样 |
| kernels/**/h100（CuTe DSL） | 蒸馏用的参考（ORACLE），只给 teacher | 原样 |
| 上游测试 test_milestone.py、test_resume_invalidation.py | 本仓库 pytest 一起跑（69 项） | 原样 |
| 外层循环（12k 行 driver）、任务系统、GPU 作业、recon 工具 | **没有引入** | 用本仓库已有的循环、评测和 profile 代替 |

所有引入文件都在 `vendor/forgekernel/`，固定在上游 commit `b2c8ae85`，未做修改（`UPSTREAM.md`）。

**适配说明告诉 teacher 的差异**（`harness/forge/adapter.md`）：
- 比赛约束：H20、不能用 CUTLASS 头文件、Python 里不能出现 torch、sm_90a 指令要加 guard、按每个用例计分；
- 本仓库没有的输入（NCU 基线档案、计时窗口契约、SASS 工具、probe 通道）一律跳过，不要请求；
- 知识库条目在 H100 上认证，在 H20 上还没复核。

**本仓库补上的部分：**
- 用 `str.replace` 渲染 prompt 时检查：每个 prompt 用到的 `{TOKEN}` 都必须有绑定（测试覆盖 4 个角色 × 2 种语言）。
- L0 边界的机械检查：里程碑里如果有一行（≥40 字符）和参考源码逐字相同，就判为违规。上游只靠 prompt 约束这一点。
- 新里程碑用上游 authoring 模式校验，不通过就把违规项交回 teacher 重写，最多 3 次；补丁用 patch 模式校验（`baseline=` 补丁前的文本），失败则恢复原文件。

## 3. 在循环里怎么运作

```
teacher: distill(ORACLE) ──► problems/<题>/milestone.md (v1, 通过上游校验)
                                   │
学生每轮：prompt 只给下一行决策（原文） ──► 候选 ──► lint / schedule / 规则 / M0 冻结检查 ──► GPU
                                   │                                  │
             正确但更慢 → 成为「里程碑分支」，下一轮在它上面继续      正确且更快 → 保留，成为新参考代际
                                   │
         阶段内决策全部完成 → 核对 Gate 的端到端线 → M0 PASS 则冻结架构
                                   │
平台期或决策用完仍未达标 → teacher：diagnose（读客观轨迹）→ patch（改里程碑）
                         → compute_resume 让受影响的已完成决策重做；改到 M0 就解冻
```

- **一次一行**：学生 prompt 里出现「里程碑模式」段，内容是下一行决策的原文（⊗ 伴随决策一起落地），round_report 写 `milestone_decision: D0.2`。
- **里程碑分支**：M0 的脚手架常常先比当前最优慢。正确但更慢的候选不替换当前最优，而是成为下一轮的父代，直到快过当前最优。这对应 ForgeKernel「学生在自己的树上继续构建」。
- **Gate**：端到端性能线由驱动自动核对（阶段内最后一个决策的实测总时间对比阈值）。机制验证线需要 ncu，目前记为 UNVERIFIED，可以人工用 `gate --mechanism PASS|FAIL` 设置；M0 机制判 FAIL 会解冻。
- **M0 冻结**：冻结的是 schedule 声明的算法划分、tile、CTA 线程数、warp 角色、pipeline 结构和每 SM CTA 数。之后的候选只要改了其中任何一项，就在上 GPU 前被拒（`M0 Frozen`）。
- **teacher 再次介入**（`--teacher-agent`）：决策用完但未达到 target_ms，或者连续 `--plateau` 轮没有新的最优。诊断用上游的病因分类（G1–G5、R1–R2、INFEASIBLE），轨迹由本仓库的经验 Case 生成，只含客观记录。补丁结果记入 meta 轨迹：补丁后最优时间提升超过 1.5% 记 KEEP_PATCH，否则记 REVERT_PATCH，下次诊断不得重复这个方向。

## 4. 命令

```bash
python -m harness.forge oracles                                   # 每题建议的参考 kernel（题面抓取后再确认）
python -m harness.forge distill --problem batch_invariant_gqa --agent claude      # 用建议的 ORACLE
python -m harness.forge distill --problem fp8_moe --agent claude --oracle path/a.cu,path/b.cuh
python -m harness.forge distill --problem sink_attention --agent claude --oracle reference   # 用上一代封存的参考
python -m harness.forge status --problem batch_invariant_gqa
python -m harness.loop --problem batch_invariant_gqa --agent codex --teacher-agent claude --eval local
python -m harness.forge diagnose --problem batch_invariant_gqa --agent claude    # 手动触发诊断 + 补丁
python -m harness.forge gate --problem batch_invariant_gqa --milestone M0 --mechanism PASS
```

## 5. 局限

- ForgeKernel 的主模式是**黑盒 recon**：在 GPU 上运行、计时、profile 参考的二进制，读出它的架构，不看源码。这部分依赖它的 GPU 作业系统和 SASS 工具，**没有引入**。本仓库只支持源码模式蒸馏（teacher 读参考源码），不需要 GPU 就能写出里程碑。
- 参考 kernel 是 ForgeKernel 在 H100 上的 CuTe DSL 实现。H20 的 tensor 算力远低于 H100，带宽接近，计算受限的决策（tile、stage）需要 teacher 重新推导。适配说明里写了这一点。
- 参考 kernel 不含 batch invariance、attention sink、MoE 路由，这些要由 M0 补上（`oracles.toml` 的 note 里写了）。
- 机制验证线需要 ncu，没有本地 GPU 时只能核对端到端时间。
- 提交的 kernel 如果借鉴了这些参考，要在 `problems/<题>/notes.md` 记下来源（赛规与 Apache-2.0 署名）。
