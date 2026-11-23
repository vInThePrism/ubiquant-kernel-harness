# ubiquant-kernel-harness

九坤投资大模型性能优化挑战赛（初赛：5 道单算子优化题）的 **agent harness**。

> 状态：CUDA 本地评测、profile 和搜索驱动已实现。GPU 与网页验收、已知限制见 [交叉评审](docs/HARNESS_REVIEW.md)。第三方底座仍在规划中。
> 私有仓库：赛事规则要求题面、规则文档、demo 不得传播，所以题面原文只放本地 `problems/*/spec/`（已 gitignore）。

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
python -m harness.platform_exec login            # 弹出浏览器，手动用队长 GitHub 登录一次
python -m harness.loop --problem gemm-relu --agent codex --rounds 10      # 或 --agent claude，或 claude,codex 轮流
```
- 每轮：agent 改一个解文件并写 `round_report.md` → 驱动 lint → 平台 Submit → 保留/回滚 → 记 `archive/rounds.jsonl`、`wins_traps.md`。
- 练习赛自动提交；正式赛 `platform_exec` 会逐次要求你确认（自动化是否允许尚待主办方答复）。
- 换模型只改 `harness/loop/agents.toml`；指令只有 `AGENTS.md` 一份。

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

`--lang cute` 选择与配置的 CUDA 种子同目录、同名的 .py；已有 CuTe 配置可直接用。示例是通用 FP32 GEMM+ReLU 种子，仍须通过本机六个 shape 和零数检查。编译与 DLPack 参数绑定在计时区间之外。自动 profile 选择本地中位耗时最长的用例；手动对比其他用例时，在 `harness.local once` 后传 `--case-index 0` 等零基序号。

## 自进化怎么工作
- 脚本（零 token）：每轮结果 → `archive/rounds.jsonl`；`digest` 把它压成 ~25 行（最优轨迹、各类改动命中率、各用例涨跌、失败原因、预测偏差）；新最优自动跑 ncu → `scratch/profile_best.txt`。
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

这里 42 是示例，实际使用失败记录的 seed 和归档源码。每个种子在相同地址换一批输入再调用一次，两次都检查输出与输入副作用。局部 profile 仍是总冠军最慢 shape 的独立诊断运行。数值检查的覆盖限于已声明用例和输入分布。

设计依据是讲义第 6、14、19、24–28、34 页：由 agent 提出可反驳的机制解释，让脚本选择父代、执行验证、计量与晋级。相关实现参考 [PyTorch KernelAgent](https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/)。
