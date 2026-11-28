# ForgeKernel 竞赛 harness 功能对照

对照对象：ForgeKernel 交接包（2026-11-28，`forge competition` 的 60 个子命令、teacher/student 两个角色模板、
`docs/competition_harness/` 与 `shared_knowledge/`）。逐项列出本仓库的对应实现。
"已覆盖"指功能等价或更强；"部分"与"未覆盖"写明差在哪里。

## 角色（teacher / student）

| ForgeKernel | 本仓库 | 状态 |
|---|---|---|
| teacher：用当前合同、最佳官网回执和逐项耗时，给出一个实验：父版本、目标用例、预计省下的总时间、推翻条件、被推翻后的下一步；跨题结论标为假设；引用资料当数据 | 反思轮 `harness/loop/reflect_prompt.md`（每条假设要写父版本、预期 μs、推翻条件、若被推翻）；里程碑 teacher `harness.forge` | 已覆盖 |
| student：在已确认的 ABI 和允许文件内实现；测完整入口；独立参考校验；报告最大回退项、轮间波动、预测相反的条件；冻结实测源码并核对哈希 | 编码轮 `round_prompt.md` + `round_report.md`（新增 `target_inputs`、`correctness_risk`）；驱动记录父代/候选 SHA-256；`harness.review` 报告最大回退项与 MAD | 已覆盖 |
| 两个角色都收到同一份迭代审查指南 | 编码轮与反思轮都附 `docs/knowledge/iquest/ITERATION_REVIEW.md`（约 1.2k token，`HARNESS_ITERATION_GUIDE=0` 关闭） | 已覆盖 |
| `candidate from-student`：校验结构化回复属于当前任务/合同，必须有 changes、target_inputs、correctness_risk | 驱动解析 `round_report.md`、限定可改文件、拒绝越界编辑；每轮记录自动绑定当前合同版本与计分口径（`contract_version`、`scoring_key`） | 已覆盖 |

## 命令逐项

| ForgeKernel 命令 | 本仓库 | 状态 |
|---|---|---|
| `problem add / update-contract / list`（约 60 个带证据的合同字段，未知/已核实/矛盾三态，版本不可变） | `python -m harness.contract sync / update / show / list / unresolved`：同一套 60 个字段与三态，证据快照与哈希，版本只增不改；`init_problem` 结束时生成 v1，驱动每轮 sync | 已覆盖 |
| `task create / list` | 每题一个 `problems/<slug>/`，驱动按题运行 | 已覆盖 |
| `candidate freeze / list / show / diff` | 每轮归档候选源码 + SHA-256（`archive/candidates/`、`rounds.jsonl`），失败保留 kernel/父代/diff（`harness.evolve show`） | 已覆盖 |
| `candidate export`（导出前核对源码树哈希） | autosubmit 提交前 lint，Accepted 后核对详情页源码（`same_source`） | 已覆盖 |
| `candidate repeat`（同源码再测一次官网） | `python -m autosubmit submit --repeat N`（只复测已 ACCEPTED 的源码，仍受名额上限）；驱动在官网结果 UNCERTAIN 时自动复测一次 | 已覆盖 |
| `candidate record-preflight / run-preflight` | `harness.preflight`（nvcc/ptxas、CuTe JIT、schedule 检查），比 ForgeKernel 的空适配器更完整 | 已覆盖 |
| 静态检查：禁用符号、头文件白名单、字符上限、asm/计时/进程调用 | `harness.lint`（禁用符号、头文件白/黑名单、524288 UTF-16 上限；新增计时/进程调用警告）+ `harness.rules` | 已覆盖 |
| 静态检查：函数签名与题面逐字一致、starter 可编辑区域 | 提交前 `harness.contract.signature_check`：候选须含已核实签名（参数名可换、类型逐字一致）与字符上限；`starter_regions` 字段已有，IQuest 平台没有可编辑区域，区域比对未实现 | 签名已覆盖，区域部分 |
| 静态检查：候选不得原样包含外部参考源码 | 本仓库规则相反：允许保留许可声明的移植，license 为 NONE 的只读 | 有意不同 |
| `submission record / history`（手工录入官网回执、原始反馈哈希） | autosubmit 自动提交并记录 `archive/platform_results.jsonl`；手工提交用 `official_baseline.json` 导入 | 已覆盖 |
| `scoreboard / best / report` | `archive/auto_status.md`、`harness.loop.leaderboard`、驱动的总冠军状态；冠军只从与当前计分口径可比的成绩里选，T_std 变了会在新口径下重测基线（`--repeat`） | 已覆盖 |
| `promote`（只有超过噪声才晋级：BETTER / UNCERTAIN / NO_CONFIRMED_GAIN / INCOMPARABLE） | `driver.forgekernel_promotion`（默认，`HARNESS_PROMOTION=legacy` 退回旧规则）：两版同口径全部官网样本的中位数比较，容差 = 合同 `noise_floor`，未核实取 1%；BETTER 保留，UNCERTAIN 先复测再定，仍不确定或口径不可比就 hold | 已覆盖 |
| `rollback / restore` | 每次保留一次 git commit，回滚由驱动完成；`autosubmit` 从平台恢复本账号最快提交 | 已覆盖 |
| `experiment`（单个候选的全部证据） | `rounds.jsonl` 的 `evidence` 路径（源码身份、逐 shape 原始计时、配对对照、review 报告） | 已覆盖 |
| `route`（按题面信号选算子家族、搜索空间、正确性风险） | `python -m harness.experience route`；家族搜索空间附进每轮 prompt | 已覆盖 |
| `prompt teacher|student` | 驱动每轮自动生成编码/反思 prompt | 已覆盖 |
| `branch create / list`、`next` | `--branch-every`（逐形状冠军当父代）、`--beam-width`、驱动自动挑下一步 | 已覆盖 |
| `next` 在提交接口字段未核实时停下（resolve_contract） | 驱动提交前检查 packaging_format / required_files / entrypoint / signature 已核实、关键字段无矛盾，否则本轮记为 `Contract Unresolved`，不花名额 | 已覆盖 |
| `next` 只送"成对复测 keep_for_official 且父版=当前最佳"的候选 | `HARNESS_REVIEW_CONDITIONS="cold fixed"` 打开送测前成对复测门（默认关；retest 时 `HARNESS_REVIEW_ON_RETEST=submit|hold`） | 已覆盖（可选） |
| `knowledge sources / ingest / audit / discover / search / show` | `harness.refs`（catalog.toml 固定 commit、许可证识别、agent 联网找参考、稀疏检出）、`harness.loop.refindex`（参考文件目录） | 已覆盖；没有离线全文检索索引 |
| `knowledge harvest / recall` | `harness.experience`（KOPE 用例、效果标签、血缘、跨题迁移）；`python -m harness.experience lessons`（练习赛同名题优先、其次同家族） | 已覆盖 |
| 19 个入选案例、30 题榜单索引、27 日三题复盘 | `docs/knowledge/iquest/`（文档、`ranked_lessons.json`、30 份 lesson.json、家族信号表） | 已覆盖 |
| `campaign create / add / claim-next / status / task-status` | `python -m autosubmit auto --parallel 3`，一键全场并行 | 已覆盖 |
| `campaign observe-queue / watch-queue / reserve-submission / finish-submission / release-submission`（账号级唯一提交槽） | autosubmit 全局评测锁 + 名额硬上限 | 已覆盖 |
| `remote configure / list / show` | `--gpu-ssh` SSH 别名、`配置H20免密.command`、断线重连 | 已覆盖 |
| `remote create / add-candidate / run / commands / plan / record / summarize / show-experiment`（JSON 批量计划、上传字节校验） | `harness.loop.remote` + `remote_worker`（远端计时、ncu、扫参） | 部分：没有通用 JSON 批量计划 |
| `remote screen / confirm`（胜轮、MAD、最大回退项、源码哈希、条件分歧） | `python -m harness.review screen / confirm / measure` | 已覆盖 |
| 计时条件：冷缓存、固定地址、轮换 16 对地址 | `cold`、`fixed`（warm）、`platform` | 部分：缺轮换地址 |
| GPM 计数器（`nvidia-smi dmon --gpm-metrics`） | 用 ncu 两阶段诊断代替 | 未覆盖 |

## 仍不是超集的地方

1. **轮换地址计时条件与 GPM 计数器。** 需要在 `harness/local/run.py` 加一种 `HARNESS_CACHE` 取值。
2. **starter 可编辑区域比对。** 字段已有；IQuest 平台没有可编辑区域，比对逻辑未实现。
3. **通用远程批量计划**（任意文件、任意命令、上传后逐字节核对）。
4. 交接包里非竞赛部分的 `skills/`（ncu-trace、sass、stall 等）和 `hw_kb/*/sm100`（Blackwell，与 H20 无关）没有引入。

## 与 ForgeKernel 有意不同的地方

- 候选可以移植保留许可声明的参考代码（ForgeKernel 拒绝原样包含外部源码）。
- 两版积分都在 1.5 倍封顶时，改按总时间比较（ForgeKernel 只比积分，封顶后无法区分）。
- 合同里 `ranking_metric` 未核实时按总时间比较（ForgeKernel 判为不可比，会让无人值守的搜索停住）。
- 没有 `problem.toml` 时不建合同、退回旧规则。
