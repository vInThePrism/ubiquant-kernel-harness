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

## 实验审查：成对统计与 IQuest 练习赛经验（来自 ForgeKernel 交接包）

候选在送官网前，用多种缓存条件、基线与候选轮流先跑，再看胜轮和波动，而不是只看一次总时间：

```bash
# 在有 GPU 的机器上（远程 H20 模式就在 H20 机器上跑，再把 out/ 拷回来）
python -m harness.review measure --problem kl-loss --baseline OLD.cu --candidate NEW.cu \
    --conditions cold fixed --groups 5 --iters 65 --out scratch/review
python -m harness.review confirm scratch/review/timings.tsv scratch/review/checks.log \
    --cases 5 --groups 5 --conditions cold fixed --baseline-source OLD.cu --candidate-source NEW.cu
```

`confirm` 给出每个条件的胜轮、节省量中位数、最小到最大、轮间 MAD、逐用例收益、最大回退项，核对日志里的源码哈希，
并在条件互相矛盾时提示（`decision` 只是建议，是否提交仍由人决定）。`measure` 目前支持 `cold`、`fixed`（warm）、`platform`
三档；"轮换地址"本地评测尚未实现，见 `harness/review/measure.py` 的说明。每次 B-A-A-B 复测也会在结果里附 `review` 字段。

`python -m harness.experience lessons --problem SLUG` 查 IQuest 练习赛的迁移经验（同名题优先，其次同算子家族；`docs/knowledge/iquest/`，来源与注意事项见该目录的
`NOTICE.md`）。`python -m harness.experience route --problem SLUG` 按题面信号选算子家族。编码轮与反思轮都附迭代审查指南和家族搜索空间；迁移经验在反思轮每次附、编码轮只在停滞时附（≤1400 字符）。

送官网前的成对复测门：`HARNESS_REVIEW_CONDITIONS="cold fixed"`（默认关，`HARNESS_REVIEW_GROUPS` 默认 3）。复测不过（discard）不提交；条件一胜一负（retest）默认仍送官网裁决，`HARNESS_REVIEW_ON_RETEST=hold` 改为不送。官网结果另记 `official_comparison`（BETTER / UNCERTAIN / NO_CONFIRMED_GAIN，噪声下限 `HARNESS_NOISE_FLOOR_US`）。与 ForgeKernel 竞赛 harness 的逐项对照见 `docs/FORGEKERNEL_COVERAGE.md`。

**题目合同与晋级（ForgeKernel 规则，默认开启）。** `python -m harness.contract sync|show|list|update|unresolved|check --problem SLUG`
维护带证据的合同（`archive/contracts/`，含题面摘录，不进 git）。驱动每轮同步合同：提交接口字段未核实就不提交；
T_std 等计分口径变了，旧成绩不再当冠军，基线在新口径下重测；官网结果只有 BETTER 才保留，在噪声内（UNCERTAIN）先用
`autosubmit submit --repeat 2` 同源码复测一次，仍不确定就保留旧冠军。开关：`HARNESS_CONTRACT=0`（整个合同）、
`HARNESS_PROMOTION=legacy`（旧晋级规则）、`HARNESS_UNCERTAIN_REPEAT=0`（不复测）。人工核实字段，例如：

```bash
python -m harness.contract update --problem kl-loss --fields '{"numerical_tolerance": {"atol": 1e-5, "rtol": 1e-5}}' \
    --note "题面 Correctness 段" --material problems/kl-loss/spec/problem.md
```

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

### Mac 编排远程 A 轨与平台 B 轨

双击 `开始双轨.command`。它读取 Mac 已配置的 SSH 别名 `iquest-h20`，也可用
`HARNESS_GPU_SSH` 指定其它别名。首次使用前，确认
`ssh iquest-h20 true` 可以连接。若服务器使用密码，一键入口启动时输入一次，后续请求复用该 SSH 会话。
远端需要 CUDA 版 PyTorch、`nvcc` 和 `nvidia-smi`，本地评测支持 Python 3.10。
若远端解释器名称不同，设 `HARNESS_GPU_PYTHON` 为解释器的名称或绝对路径。
Codex CLI、比赛浏览器会话和提交预算保存在 Mac。

每道题需要与比赛用例匹配的 `problems/<slug>/local.py`。驱动优先从官方提交档案
恢复已知冠军，校验源码哈希，随后复用同源码、同评测环境的远程全套数据。
手动提交且尚未进入档案的已验证冠军，可参照 Softmax 的
`official_baseline.json` 导入官方结果，`source_sha` 填入原始提交源码的完整 SHA-256。

要单独搜索一道已接入的题，可在 Mac 运行：

```bash
python -m harness.loop --problem softmax --agent codex --eval local+platform --gpu-ssh iquest-h20 --rounds 1
```

A 轨返回校验、逐用例耗时和编译资源。有 NCU 权限时添加关键用例的硬件证据。
Agent 可以在轮次报告填 `screen_case_index`，针对只影响一个分派的改动先测该用例。
双轨筛选比较实测耗时。目标用例严格快于冠军就跑全套。全套正确且总耗时严格快于冠军就进入平台 Run 和 Submit。
无计数器时同样可以进行编译反馈、计时与筛选，可设置 `HARNESS_NCU=0` 直接跳过采集。

2026-11-26 起的行为（练习赛排障后）：

- **计时口径**：默认 `HARNESS_TIMING=kernel`，输出清零移出计时区，计时前用 `torch.cuda._sleep` 让 GPU 先忙，
  隐藏 CPU 发射延迟。旧口径（清零也计时）用 `HARNESS_TIMING=zero`。启动时打印 `calibration`：冠军在 A 轨与官方的逐用例对照，
  默认只告警，`HARNESS_CALIBRATION=strict` 时不一致就停。
- **判定**：候选在 A 轨的同一次 SSH 调用里和冠军先后各测一次，只要比这次的冠军快就去平台 Run + Submit。
- **断线**：每次请求前检查复用连接，断了用密钥重建；连接类错误按退避重试 `HARNESS_SSH_RETRY_S`（默认 900 秒）。
  仍不可达时该轮记为 `infra`：不算 agent 失败、不进历史摘要，候选留着下次启动直接重测。先双击一次 `配置H20免密.command`。
- **新题**：没有 `local.py` 时不再跳过，按新题生成种子（平台 Run 验证），搜索自动只走平台 B 轨。
- **给 agent 的反馈**：逐用例理论下限（最少 HBM 流量 ÷ H20 带宽；`local.py` 可选提供 `flops(case)`）与剩余空间排序，
  以及 SASS 访存摘要（`LDG.128` 向量化 / 标量读、`LDL/STL` 溢出、寄存器与共享内存）。
- **起点 = 平台上本账号的最强提交**：双轨的 seed 阶段先运行
  `python -m autosubmit import-best --contest C --problem P --lang cuda`，从 My submissions 取最快的 Accepted 提交，
  从详情页的 Monaco 编辑器读完整源码，写成 `problems/P/scratch/platform_best.cu` 与 `official_baseline.json`，
  再从它开始搜索，不生成种子。只有平台上一次 Accepted 都没有时才生成种子。`HARNESS_IMPORT_BEST=0` 关闭。
- **参数扫描**：agent 在常量定义行尾写 `// @sweep 32,64,128`（CuTe 用 `# @sweep`）。驱动在远程 H20 上一次 SSH 调用里
  并行编译全部组合（`HARNESS_SWEEP_JOBS`，默认 8 路）、逐个校验并计时，最快的取值写回候选后再走正常筛选。
  组合数超过 `HARNESS_SWEEP_MAX`（默认 24）时逐个参数单独扫，再把各参数最优值合起来补测一次。扫描表写进下一轮反馈。

### 省 token 与提交门槛（2026-11-26 第二次练习后）

- **agent 精简环境**（`harness/loop/agent_env.py`）：codex 用 `~/.cache/kernel-harness/codex-home`
  （只有登录凭据和模型设置，不加载插件、skills、MCP），启动前用 `codex login status` 验证，失败自动用原配置；
  claude 按 `claude --help` 探测，只加支持的 `--strict-mcp-config`、`--setting-sources project`、`--disable-slash-commands`。
  关闭：`HARNESS_AGENT_LEAN=0`。
- **prompt 内联**：解文件全文、insights、wins_traps、notes 末尾 60 行、题面和 def.py 直接附在 prompt 末尾，agent 不用再读。
  之前参考 kernel、跨题经验、失败语料这几段是在生成命令之后才拼接的，实际没发出去；现在会发，跨题经验限 2500 字符。
- **反思**默认只在连续 `--plateau` 轮无提升时做（`--reflect-every 0`）。
- **提交门槛**：A 轨上候选要比同次重测的冠军快 ≥ max(0.3%, 0.5 μs, 冠军历次重测的波动) 才送平台；
  门槛和理由写进每轮 prompt。`HARNESS_SUBMIT_MIN_PCT=0 HARNESS_SUBMIT_MIN_US=0` 恢复“快一点就交”。

### 搜索效率（2026-11-26 第三轮修改）

- **零 token 自动调参**（`harness/loop/autotune.py`）：冠军里扫过的参数（`// swept a,b,c -> v`）最优值落在范围边上时，
  驱动在每轮 agent 之前自动往外扩一步（2 的幂乘/除 2，否则按原步长）在 H20 上扫，更快就走正常提交流程。
  agent 额度用完时先把能扩的都扩完再暂停。试过的值记在 `problems/<题>/scratch/autotune.json`。关闭：`HARNESS_AUTOTUNE=0`。
- **断网不再空转**：agent 因网络失败退出（`NETWORK_DOWN` 关键词）记为 infra，驱动每分钟检查一次网络，最多等
  `HARNESS_NET_WAIT_S`（默认 1800 秒）。一键窗口被关掉时各题驱动随之退出；启动脚本用 `caffeinate` 防止 Mac 休眠。
- **prompt**：`@sweep` 要求每个分派至少标 2 个参数、组合数接近 `HARNESS_SWEEP_MAX`；远程模式删掉本机用不了的编译工具说明。

### 写更快算子的策略（2026-11-26 第四轮修改）

- **实测下限**：A 轨每个用例顺便测一次同流量的显存到显存拷贝（`copy_us`，关闭：`HARNESS_COPY_FLOOR=0`），
  “下一轮优化目标”按“实测耗时 − 实测下限”排序，达到下限 95%（`HARNESS_NEAR_LIMIT`）的用例标“优先级低”；
  整题剩余空间不到提交门槛两倍时，prompt 提示只剩结构性改动有用。默认不停止搜索（没满分就一直优化）；
  `HARNESS_STOP_NEAR_LIMIT=1` 才会在接近极限时停掉该题的 agent 轮。
- **形状事实**：同一张表里给出每个用例的参数形状、流量、平均每 SM 分到的数据量。
- **逐用例对比**：每轮反馈开头是候选与同次重测冠军的逐用例变化；所有用例都没变时自动在 wins_traps 记一条“[无效] …不是瓶颈”。
  报告新增 `predicted_cases`（逐用例预测），prompt 显示最近几轮的预测偏差。
- **移植轮**：连续 `--plateau` 轮无提升时，下一轮改为把 refs.toml 里还没移植过、许可允许复制的 seed/oracle 参考原样移植，
  配置常量全部标 `@sweep`（记录在 `problems/<题>/scratch/port.json`，关闭：`HARNESS_PORT=0`）。

### 换写法轮（2026-11-26 第五轮修改）

- 每 `HARNESS_STRUCTURE_EVERY`（默认 2）轮一次，或连续 2 轮无提升时，编码轮改为“换写法轮”：针对剩余空间最大的用例，
  agent 在同一个解文件里实现 3 种结构不同的写法，用 `constexpr int kVariant = 0; // @sweep 0,1,2` 选择，
  驱动一次编译、校验、计时，最快的写回再与冠军比较。至少一种照搬 vendor/refs 里的开源结构。
- prompt 要求按形状特征（轴是否连续、行长档位、行数相对 SM 数、对齐）分派并保留通用兜底，禁止按用例精确元素数打表。
- 每种写法的实测耗时记在 `problems/<题>/structures.md`（只记事实与代码路径），之后每轮附在 prompt 里。关闭：`HARNESS_STRUCTURE_EVERY=0`。
- 工作副本现在包含 `docs/SCHEDULE_V2.md` 和 TMA 示例，agent 可以写 TMA / mbarrier 流水线。
- 换写法轮的三个变体分工：0 = 复用写法库里该用例最快的写法；1 = 照搬一个还没移植过的参考；2 = 组合两者再加另一个参考的手法。
  参考实现目录（`harness/loop/refindex.py`，零 token）列出每个参考文件里的 kernel/函数及行号，agent 只按行读，不整读参考文件。
  通过校验的每个变体单独存进 `problems/<题>/variants/`（开关固定成该变体），耗时记在 `structures.md`；报告里提到的参考仓库自动记为已移植。

### 孵化期、补充侦察、两遍读下限、启动诊断（2026-11-26 第六轮修改）

- **孵化期**：换写法轮里最快的新写法（变体 1/2）若慢于冠军，记为挑战者（`problems/<题>/scratch/challenger.json`）。
  之后的换写法轮改为“孵化轮”：在挑战者分支上只调这条路径，和它自己之前的最好比；快过冠军就正常转正提交；
  `HARNESS_INCUBATE_ROUNDS`（默认 3）轮后差距没缩小、或 2 倍轮数仍没赢就放弃，结果记进 structures.md。
- **变体 0 固定为当前冠军**，写法库只作变体 2 的素材。
- **补充侦察**：可复制参考都移植过、又没有挑战者时，自动跑 `python -m harness.refs more`（联网 scout 一次，每题一次，
  `HARNESS_RESCOUT=0` 关闭），只新增参考，不动已有的。
- **两遍读下限**：A 轨记录输入流量 `in_bytes`；离一遍读下限较远的用例，同时给出“输入要读两遍”的下限。
- **启动诊断**：单用例测量（预筛、扫描）时用 CUPTI 活动追踪记录每个 kernel 的 grid、block、寄存器、共享内存、估计驻留，
  扫描汇总里每种写法附一行（CTA 数、每 SM 驻留、波数）。`HARNESS_LAUNCH_FACTS=0` 关闭。

## 2026-11-26：不卡提交门槛 + 排行榜对照
- 默认不设提交门槛：A 轨上候选比同次重测的冠军快就送平台；逐用例比较时剔除 ±1% 内抖动后合计更快，也送平台
  （只改目标用例时，其他用例的抖动不再盖掉真实提升）。恢复门槛：`HARNESS_SUBMIT_MIN_PCT=0.3 HARNESS_SUBMIT_MIN_US=0.5 HARNESS_SUBMIT_USE_SPREAD=1`。
- 排行榜：把比赛榜单页面整页复制，存成 `archive/leaderboard/<任意名>.txt`，驱动自动解析（或手动 `python -m harness.loop.leaderboard 文件`）。
  平台分数 × 总耗时 是常数，所以能换算出“榜首大约多少 μs”，写进每轮 prompt；榜首比我们快 1% 以上时，不再提示“已接近实测极限”。

## 2026-11-27：ncu 诊断闭环（指标少而准 → 确定性诊断 → 可核对的处方 → 自动复盘）
参考公开 kernel agent 的做法（KernelAgent 的瓶颈报告与复盘、CudaForge 的精简指标、CuTeGen 的延迟给 profiling、TIRx 的“确定性工作别花 token、存具体 kernel 不存总结”），
ncu 反馈从“把指标丢给 agent”改成驱动先判断、agent 只做选择：

1. **精简指标**（`harness/profile/memdiag.py`）：每个用例聚合成一个硬件指纹（多搬比例、DRAM 吞吐、占用率、波数按 78 SM、
   SM 负载均衡、long scoreboard、L2 命中、溢出）。诊断块只列这一类瓶颈的 3–4 个关键指标，其余留在 `archive/evidence`。
2. **确定性诊断**：访存受限按“多搬了吗 → 跑满带宽了吗 → 并行度/资源/延迟哪个不够 → 已到上限”分类，小用例单列（启动/尾部延迟）。
   另一路是 **ncu 自带规则**（2023.2 起带“预计加速”），取前 3 条，并标出两路是否一致（`harness/profile/rules.py`）。
3. **源码热点**：SourceCounters 给出 warp 卡得最多的 3 行源码（`-lineinfo` 已开）。
4. **可核对的处方**：每条处方有固定 id（P-ilp、P-onepass、P-regs…）、依据的指标和预期变化。agent 在报告里写
   `prescription:` 和 `predicted_metrics:`；拿不准时把 2 个处方写成 `kVariant` 变体，扫描后按胜出的变体记账。
5. **自动复盘**（`reflect_round`）：候选与冠军在同一用例上的 ncu 指纹对比 × 该用例是否变快 →
   有效 / 瓶颈不在这里（此用例禁用该处方）/ 修法没生效 / 侥幸。写进 `problems/<题>/diagnosis_log.md` 和 `scratch/diag_memory.json`，下一轮 prompt 附最近几条。
6. **硬件指纹库**：每个 profile 过的候选、冠军和写法库最新几个版本在目标用例上的指纹写进 `problems/<题>/fingerprints.md`（附在 prompt 里）。
7. **测量条件**：ncu 默认不清缓存、不锁频（`HARNESS_NCU_CACHE` / `HARNESS_NCU_CLOCK` 可改）；另跑一次清 L2 的耗时，给出“让数据留在 L2”的上限。
   换写法轮只给瓶颈大类和关键指标（不给处方和热点，避免结构未定时去微调）。

开关：`HARNESS_NCU=0` 全关；`HARNESS_NCU_RULES=0` 不采规则/热点；`HARNESS_NCU_COLD=0` 不测冷 L2；`HARNESS_TARGET_SMS`（默认 78）；
`HARNESS_FP_LIBRARY`（启动时给写法库测几个指纹，默认 4）。启动脚本默认 `HARNESS_NCU=auto`：GPU 机上 ncu 没权限时第一次失败后自动关闭。

## 2026-11-27：在 H100/H200 上模拟 H20（78 个 SM）
H20 和 H100 是同一颗 GH100，单个 SM 完全一样；差在 SM 数（78 vs 132）和显存带宽（≈4.0 vs 3.35 TB/s）。
访存受限 kernel 能不能跑满带宽取决于“每个 SM 在途的数据量”，整卡 H100 上调出来的 CTA 数、每线程加载量放到 H20 上会偏小。

- **占位 kernel**（`harness/local/emu_h20.py`）：每次计时前，在 non-blocking stream 上启动（设备 SM 数 − 78）个占位 CTA，
  每个占满一个 SM（满共享内存 + 1024 线程 × 64 寄存器），只做 `__nanosleep` 空转，不碰显存。等全部驻留后再计时，计时结束释放。
  占位 CTA 自带超时（`HARNESS_EMU_HOLD_MS`，默认 2 s），主机异常也不会卡死 GPU。
- **SM 数谎报**：模拟时编译加 `-include h20_emu.h`，`cudaDeviceGetAttribute(MultiProcessorCount)` / `cudaGetDeviceProperties` 返回 78，
  persistent kernel 按 78 个 SM 开 CTA。提交到平台的代码不变。
- **自动启用 + 自检**：A 轨 GPU 的 SM 比 78 多且不是 H20 时自动开启；启动时先在远端自检（占位后 4×SM 个小 CTA 实际落在几个 SM 上，
  必须正好 78；同时给出模拟前后的拷贝带宽），不通过就不启用。`HARNESS_EMULATE_SMS=0` 关闭，设成别的数就模拟那个 SM 数。
  也可以手动跑：`python -m harness.local.emu_h20 --check`。
- **校准**：`python -m harness.loop.calibrate_emu --problem rms-norm` 把本题提交过的候选（源码在 `archive/candidates/`）在模拟机上重测，
  算“模拟机判断谁更快”与 H20 官方的两两一致率、逐用例换算比例、平台噪声。一致率 ≥ 80% 才把模拟机当 A 轨用；否则只用它跑 ncu。
- 剩余差异：显存带宽 3.35 TB/s 低于 H20 的 4.0（H100 在 78 SM 上每 SM ≈43 GB/s，H20 ≈51 GB/s），所以只比相对快慢和“达到峰值的百分比”，
  不比绝对 μs；L2 是 50 MB（H20 60 MB），输入在 50–60 MB 之间的用例模拟结果不可信。ncu 会串行重放 kernel，profile 时不做占位（波数已按 78 SM 换算）。
