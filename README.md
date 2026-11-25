# ubiquant-kernel-harness

九坤投资大模型性能优化挑战赛（初赛：5 道单算子优化题）的 **agent harness**。

> 状态：CUDA 本地评测、profile 和搜索驱动已实现。GPU 与网页验收、已知限制见 [交叉评审](docs/HARNESS_REVIEW.md)。第三方底座仍在规划中。
> 私有仓库：赛事规则要求题面、规则文档、demo 不得传播，所以题面原文只放本地 `problems/*/spec/`（已 gitignore）。

## 最快开始：双击 `开始比赛.command`

在 Finder 里双击仓库根目录的 **`开始比赛.command`**，弹框里填比赛网址（或其中任意一道题的网址），然后就不用管了。可选参数写在仓库根目录的 `.auto_args`，例如每题 10 次：`--per-problem 10`。

**每道题的流程**

1. 抓题面 → **找开源强参考**（`harness.refs`：claude 读 `harness/refs/catalog.toml` 的已核实库目录、必要时联网搜 GitHub，写 `refs.toml`；脚本按固定 commit 稀疏检出到 `vendor/refs/`，识别许可证；找不到就按关键词兜底，保证一定有 seed；平台同源的 `tensara/problems` 题目定义也一并拉下）→ agent **从 seed 参考移植**种子解（不从零写，保留许可声明），参考同时作为 ForgeKernel teacher 的 oracle → **平台 Run 验证**（只跑 sample，不占提交名额），没过就把编译报错 / sample 差异交回 agent 修，最多 3 次。
2. 搜索循环，每轮：
   - 编码 agent（默认 codex）按 `insights.md` 的假设改一处 → schedule/lint/规则检查；
   - **平台 Run 关卡**：编译失败或 sample 算错，把平台报错交回 agent 修（最多 3 次），一直不过就记为失败、**不提交**；
   - 过了 Run 才 **Submit**（占名额），拿到逐用例耗时；看起来变快 8% 以上再交一次确认（平台噪声约 ±8%），更快就保留并 git commit，否则回滚。
3. 每 4 轮或停滞时，反思 agent（装了 claude 就用 claude）重写 `insights.md`；
   （ForgeKernel teacher 与自进化在无 GPU 的平台轨上默认关闭：只耗 token 不出结果；有本地 GPU 时可在 hooks.toml 打开。）
4. 名额：整场 `--budget`（默认 100）、每题 `--per-problem`，由冻结的提交层在评测锁里强制；同一份源码永远不会提交第二次（直接复用旧结果）；按排名计分，所以不设封顶停止，一直搜到名额用完；连续 3 次网页出错自动停。

**轮数与名额的关系**：Run 不占名额，所以编译错误、sample 错误、反思、蒸馏都不花提交次数；只有过了 Run 的候选才花 1 次（暂时领先时 2 次）。每题 10 次大约能正式测 5–9 个候选，中间的修错轮数不限。

进度在终端滚动；`archive/auto_status.md` 是汇总表；刷新最好成绩弹 macOS 通知。关掉窗口即停，再双击接着跑（不重测已有成绩）。

**两层分离**：`autosubmit/`（提交、名额硬上限、调度）是冻结的稳定层；`harness/` 等实现层随便迭代，只要满足 `autosubmit/hooks.toml` 的三条命令契约（[CONTRACT.md](autosubmit/CONTRACT.md)，`tests/test_autosubmit_contract.py` 守护）。启动脚本不会自动 `git pull`。

## 它是什么

Claude Code / Codex CLI 是现成的 agent（模型 + 循环 + 工具）。本仓库是它们的 **harness**：
指令、判卷人、状态存储、护栏、知识。agent 在本仓库目录里启动，读 `AGENTS.md`（`CLAUDE.md` 为其软链接，Claude Code 与 Codex/GPT 通用），
调用 `harness/` 里的命令，只修改自己被允许修改的文件。

```
你（教练） ──设定目标/审阅/提交──▶  harness（本仓库）  ◀── agent（Claude Code / Codex，跑在 Hopper GPU 机上）
                                        │
                                        └─ 本地镜像评测（尽量贴近平台） ──▶ 候选解 ──▶ 人工/浏览器提交平台
```

## 快速开始（B 轨：只用平台，不需要租卡）

在你自己的电脑上（需要能弹出浏览器）：
```bash
pip install playwright && python -m playwright install chromium
python -m autosubmit login                        # 弹出浏览器，用 GitHub 登录一次（登录完自动继续）
python -m harness.loop --problem gemm-relu --agent codex --rounds 10      # 或 --agent claude，或 claude,codex 轮流
```
- 每轮：agent 改一个解文件并写 `round_report.md` → 驱动 lint → 平台 Submit → 保留/回滚 → 记 `archive/rounds.jsonl`、`wins_traps.md`。
- 练习赛自动提交；正式赛 `autosubmit` 会逐次要求你确认（自动化是否允许尚待主办方答复）。
- 换模型只改 `harness/loop/agents.toml`；指令只有 `AGENTS.md` 一份。

### 接入新题（全自动，不提交）

```bash
python -m harness.loop.init_problem https://competition.iquestlab.com/contests/<contest>/problems/<slug> --agent codex
```
用已登录的浏览器抓题面和起始代码到 `problems/<slug>/spec/`（gitignore），生成 `problem.toml`，由 agent 写 `notes.md` 与正确优先的种子解并通过 lint。只刷新题面：`python -m autosubmit fetch URL`。

## A 轨：有 ncu 的 GPU 机（推荐）

在 Hopper 机上（需要 nvcc、ncu、torch）：
```bash
python -m harness.local all --problem gemm-relu --file problems/gemm-relu/solution/solution.cu   # 先确认能编译、正确、计时
python -m harness.profile --nvtx-range harness_solution -- python -m harness.local once --problem gemm-relu --file problems/gemm-relu/solution/solution.cu
python -m harness.loop --problem gemm-relu --agent codex --eval local --margin 0.01 --rounds 30
```
`--eval local+platform`：本地确认变快才提交平台（平台登录要在有浏览器的机器上做）。

### A 轨 CuTe DSL

在装有 CUDA 版 PyTorch、NVIDIA 驱动及 ncu 的 Hopper 机上，使用与平台匹配的 DSL：

```bash
python -m pip install nvidia-cutlass-dsl==4.3.5
python -m harness.local all --problem gemm-relu --file problems/gemm-relu/solution/solution.py
python -m harness.loop --problem gemm-relu --lang cute --eval local --agent codex --rounds 2
```

`--lang cute` 选择与配置的 CUDA 种子同目录、同名的 .py；已有 CuTe 配置可直接用。示例是通用 FP32 GEMM+ReLU 种子，仍须通过本机六个 shape 和零数检查。编译与 DLPack 参数绑定在计时区间之外。自动 profile 优先选择相对当前总冠军绝对回退最大的本地用例；没有回退时选择耗时最长的用例；手动对比其他用例时，在 `harness.local once` 后传 `--case-index 0` 等零基序号。

## 自进化怎么工作
- 脚本（零 token）：每轮结果 → `archive/rounds.jsonl`；`digest` 把它压成 ~25 行（最优轨迹、各类改动命中率、各用例涨跌、失败原因、预测偏差）；逐候选记录 NCU 反馈，新最优的摘要写入 `scratch/profile_best.txt`。
- 反思轮（token）：每 `--reflect-every` 轮或停滞时，agent 读摘要 + ncu + 代码，重写 `insights.md`（证据 → 机制 → 排序假设）。
- 编码轮（token）：从 insights 选一条假设实现，写预测耗时；下一次反思会看到预测偏差。

## 目录

| 路径 | 内容 | 谁能写 |
|---|---|---|
| `AGENTS.md`（`CLAUDE.md` 软链接） | 唯一的 agent 指令，模型无关 | 人 |
| `docs/` | 架构、调研、规则摘要、待确认问题、知识库 | 人 |
| `vendor/` | 第三方代码原样引入（Tensara、SOL-ExecBench、KernelAgent 等），清单见 `vendor/VENDOR.md` | 人 |
| `harness/` | L0 平台镜像 → L1 lint/check → L2 bench → L3 profile → L4 档案/记忆 → L5 pack，加 guard 与驱动 | 人 |
| `problems/<id>/` | Tensara 格式题目定义、解、笔记、经验记忆 | 见 `problems/README.md` |
| `archive/` | 所有正确版本的血缘档案 | 驱动 |
| `submissions/` | 打包后的候选解 + 平台反馈 | 脚本/人 |
| `infra/` | GPU 机初始化 | 人 |

## 先读哪个

1. `docs/RESEARCH.md`：调研了哪些代码和论文，复用什么（含"平台疑似基于 Tensara"的证据）
2. `docs/ARCHITECTURE.md`：v2 架构，每层的概念、机制、复用来源，以及实现顺序
3. `docs/DUAL_TRACK.md`：有 ncu 的本地轨 + 无 ncu 的平台轨（含平台实测事实）
4. `docs/OPEN_QUESTIONS.md`：拿到模拟题后要先验证的事

## 从逐用例证据继续搜索

默认每三次提案，驱动尝试从一个逐用例赢家继续修改。如果总时间输了、某个 shape 却领先当前冠军超过 3%，该候选仍有机会成为父代。多个父代先按派生次数、再按赢得的绝对微秒数排序。缺少可验证的候选源码时，从当前冠军出发。每个新候选仍按所有用例的总成绩晋级。本地配对复测使用工作树里的总冠军作对照。用 `--branch-every 0` 可运行单父代对照实验。

```bash
python -m harness.loop --problem gemm-relu --lang cute --agent codex \
  --eval local+platform --rounds 12 --branch-every 3 --max-submissions 6
```

提交预算按本次命令计算，包括 baseline、正式评测及确认。最后一个名额产生的待确认提升不会晋级。每轮记录生成父代、总冠军和候选的 SHA-256。同一次运行中已成功测量的相同源码跳过评测。跨次运行按题目规格、评测代码、模式、语言及可观测的本地设备环境匹配历史。平台没有披露的设备状态仍未知，启动时重新测量当前文件。

`archive/rounds.jsonl` 给出决策与逐用例摘要；其 `evidence` 路径包含各次调用的源码身份和返回结果，包括本地正确性种子、逐 shape 的原始计时以及配对对照。复现数值问题可运行：

```bash
python -m harness.local check --problem gemm-relu --file problems/gemm-relu/solution/solution.cu --seed 42
```

这里 42 是示例，实际使用失败记录的 seed 和归档源码。每个种子在相同地址换一批输入再调用一次，两次都检查输出与输入副作用。局部 profile 独立运行，计分继续使用普通评测的时间。数值检查的覆盖限于已声明用例和输入分布。

设计依据是讲义第 6、14、19、24–28、34 页：由 agent 提出可反驳的机制解释，让脚本选择父代、执行验证、计量与晋级。相关实现参考 [PyTorch KernelAgent](https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/)。

## 分层表示、编译反馈与硬件诊断

| 讲义 | 可执行入口 | 反馈与覆盖 |
|---|---|---|
| 11–15、20–23 | `harness.schedule` | 题目参考与规格由驱动取哈希。候选声明算法数据流、tile、CTA、warp roles 和共享 buffer。检查定义先于使用、角色分配、读前就绪和覆盖前释放。生成 CUDA/CuTe 常量。 |
| 16 | `harness.forge` + `vendor/forgekernel` | ForgeKernel 的强参考工作流：teacher 从参考 kernel 蒸馏里程碑（上游 prompt 与校验器原样复用），学生一次实现一行决策，M0 过 Gate 后冻结，平台期由 teacher 诊断并修订。附带 ForgeKernel 的 H100 CuTe DSL kernel 与 sm90 硬件知识库。见 `docs/FORGE.md`。 |
| 16 | `harness.promote` + `harness.experience` + `harness.probe` | 保留的候选超过噪声下限后成为下一代参考，记录分 shape 实测的架构决策及适用条件。经验图跨题目、比赛和运行，保留血缘、分支和条件结果，在 token 预算内检索并附上源码。平台探针把编译和硬件事实认证进 `docs/knowledge/facts.json`。见 `docs/CROSS_RUN.md`。 |
| 15 | `harness.evolve` + `harness.rules` | 失败时原样保存 kernel、父代和 diff。agent 据此起草验证规则，gate 在子进程里要求它抓住失败且不误报任何已知正确 kernel，人工 accept 后 fixture 变成回归测试。见 `docs/SELF_EVOLUTION.md`。 |
| 13 | `harness.pipeline`（schedule v2） | 声明 warp/warpgroup 角色、寄存器重分配、N-stage pipeline 和具名 barrier。生成 full/empty mbarrier 协议、stage/phase 推导、TMA/cp.async 填充 helper、setmaxnreg 与 bar.sync 宏，并要求源码只用这些 helper。检查寄存器、smem 预算，按 Little 定律给出 stage 建议。协议由测试中的显式状态模型穷举验证。见 `docs/SCHEDULE_V2.md`。 |
| 24–28 | `python -m harness.preflight` | 在编码会话内检查整个草稿或嵌回其原始上下文的具名片段。CUDA 使用 nvcc 和 ptxas，CuTe 使用真实参数的 JIT specialization。 |
| 6、14、28、34 | `python -m harness.profile --json` | 按 launch 保存计数器、症状、竞争解释和区分实验。驱动在证据 JSON 上记录候选 SHA、case、设备及本次计时协议。 |
| 24、28 | `python -m harness.loop --sanitize synccheck --sanitize racecheck` | 本地评测可在数值验证与计时之间运行两个检查器。检查题目提供的 CHECK_CASES，无边界用例时用首个性能用例。发现问题或缺少要求的工具时，该次结果不能晋级。 |

两个 GEMM 种子展示 schedule 的完整格式。旧源码可直接测 baseline；新提案需要随源码提供 schedule。驱动会重建 `@parameters` 段，将实际评测源码、声明和结果一起归档。每个 `ready` 依赖从 writer 指向 reader，`reuse` 从各 reader 指回 writer，指向下一次对同一 slot 的写入。TMA 协议还要声明事务字节数与每个物理 slot 的 phase。检查针对声明中的 CTA 局部关系；实际线程到达次数、控制流、跨 CTA 顺序和浮点等价性仍需对应的独立验证。

```bash
candidate=problems/gemm-relu/solution/solution.cu
python -m harness.preflight --file "$candidate" --check-only
python -m harness.preflight --file "$candidate" --region epilogue --fragment /tmp/epilogue.cu
python -m harness.preflight --file problems/gemm-relu/solution/solution.py --problem gemm-relu --case-index 2
python -m harness.profile --csv counters.csv --json
```

片段需保留其在函数中的缩进和自由变量。可用 `--emit PATH` 导出通过静态检查的完整翻译单元。CUDA 编译结果记录工具链、flags、源码与二进制哈希、每个函数的 ptxas 资源和静态 SASS opcode 计数。若该二进制内嵌 PTX，还记录入口和 WGMMA、TMA、mbarrier 指令。CuTe 记录实际 JIT 参数签名及诊断。静态 opcode 说明二进制中有哪些指令；执行频次仍需相应的动态观测。平台只返回耗时时，已登记的题目可以显示 H20 解析模型的估算，峰值暂定项随结果保留。失败、计数器权限不足与工具不可用都会进入反馈。

## 高级实验入口

- `--family tiling --family split-k --beam-width 3` 并行生成不同家族的提案。校验、GPU 计时和晋级串行进行，父代从同一测量范围的已验算候选中选取。`--dispatch` 在 CUDA GEMM 的本地时间上拟合单轴分派阈值，再将阈值两侧及等于阈值的输入加入正确性检查。
- `python -m harness.seal --file FILE --region epilogue --problem gemm-relu` 从 stdin 接受 JSONL，每行含当前片段的 `prefix`。每个前缀都会独立封闭定界符并调用 preflight。调用者负责流式提交快照，编译错误返回给生成器。CuTe preflight 保存 JIT specialization 的 cubin 指令摘要，需要本地 CuTe 和 cuobjdump。
- CUDA GEMM 的 `intrinsic` 字段生成标量运算，`@cta-cycle` 绑定共享数组和同步点。二维 TMA 的标准 `KH_TMA_<buffer>::init/issue/wait/release` 调用生成每 slot 的 PTX 事务与 phase。它要求一名发起线程、全 CTA 一致到达、128 字节对齐的共享区及与传输大小匹配的 tensor map。任意手写控制流和外部 tensor map 描述符仍需运行时验证。
- `python -m harness.fpcheck 'relu(acc+bias)' 'relu(acc+bias)'` 使用 libz3 对两路 binary32 标量表达式寻找反例。CUDA 提案可用 `// @fp32 EXPR` 和 `return ...; // @fp32-result` 将此检查绑定至题目可信的 epilogue.ref。超时返回 unknown。axpy-u32 示例通过独立的模 2^32 多项式检查生成标量代码。这些检查的结论只覆盖绑定的表达式。
- `HARNESS_CACHE=warm|cold|platform` 控制计时前访问。warm 重跑相同输入，cold 在计时外写入四倍 L2 容量的缓冲区。两者规定可重复的访问序列，实际命中率仍由硬件计数器测定。在专用设备上可用 `python -m harness.local.clocks --uuid GPU-... --mhz 1200 --restore unlocked -- COMMAND` 设置频率，采样核验并在退出时恢复。恢复值应与运行前的配置一致。
- `python -m harness.local.memory --file FILE --problem gemm-relu --case-index 0` 单独调用 Nsight Systems，从设备分配/释放事件重建峰值和候选 NVTX 范围内的额外峰值。普通计时同时记录 PyTorch allocator 峰值与设备内存净变化。诊断运行的时间不参与晋级。
- `python -m harness.sol.calibrate --out rates.json` 测本卡 FP32 GEMM 和拷贝带宽。`--eval local --calibration rates.json --roofline-target .9` 要求设备 UUID、精度和用例匹配，并在效率达到目标且连续停滞时停止。实测参考峰值只适用于匹配的机制和测量条件。
- `python -m harness.loop --problem axpy-u32 --eval local --rounds 1 --agent codex` 运行第二个算子。先在同一 checkout 运行 gemm-relu，axpy-u32 的生成会话会收到有实测记录、机制匹配的其他算子源文件。重复的 schedule 诊断会缩减为可用 pytest 执行的样例，路径记录在 round 的 regression 字段。
