# 架构设计 v2（复用优先）

v1 是从赛制推出的"需要哪些部件"。v2 在调研（`docs/RESEARCH.md`）之后，给每个部件找到了现成代码，只在比赛特有的地方自己写。
第三方代码清单见 `vendor/VENDOR.md`。

---

## 1. 决定架构的约束（摘要）

| # | 约束 | 后果 |
|---|---|---|
| C1 | 平台只能网页 Run/Submit，同账号同时 1 个评测，无后台接口 | 整个优化循环在自己的 GPU 机上跑；平台只做最后的人工提交 |
| C2 | 评测卡 H20（Hopper），不给调试算力，平台无 profiler；我们自己的租卡有 ncu 权限 | 本地 ncu 是信息优势；roofline 拐点按 H20 规格算 |
| C3 | 每用例得分 `min(1.5, 标程/选手)`；耗时 = 预热后同 shape 串行 100 次、每次随机输入、取中位数；端到端 | 本地 bench 复刻这个口径和公式；"每个用例都 ≥1×"优先于"某个用例极快" |
| C4 | 平台有源码静态检查；Run 过不代表 Submit 过 | 本地 lint 与平台逐字一致；check 覆盖比平台更宽的输入 |
| C5 | 平台高度疑似基于开源 Tensara（证据见 RESEARCH §0） | **直接用 Tensara engine 当本地评测器底座** |
| C6 | agent 会优化被测量的东西（reward hacking） | 判卷人与 agent 物理隔离；agent 不能自己宣布"变快了" |

---

## 2. 分层总览

```
            ┌──────────────────────────── 驱动（沙箱外，人类所有）────────────────────────────┐
            │  loop/driver   选题 → 起 agent 会话 → 收 round_report → 门控 → 提升/回滚 → 写档案与记忆 │
            └───────────────┬──────────────────────────────────────────────▲────────────────────┘
                            │ 启动（bwrap 沙箱，仓库只读，仅解目录可写）      │ round_report.md
            ┌───────────────▼──────────────────────────────────────────────┴────────────────────┐
            │  agent（Claude Code / Codex，订阅登录）                                              │
            │  读：SKILL、notes、wins_traps、档案摘要、profile 摘要  →  改 solution  →  自测           │
            └───────────────┬───────────────────────────────────────────────────────────────────┘
                            │ 可调用（只读工具）
   ┌──────────┬─────────────┼──────────────┬──────────────┬──────────────┐
   ▼          ▼             ▼              ▼              ▼              ▼
 L1 lint   L1 check      L2 bench       L3 profile     L4 archive     L4 memory
 (Tensara  (Tensara      (九坤口径      (KernelAgent   (血缘档案,     (wins/traps,
  扫描+KB   checker+      +锁频+GPU锁    ncu+roofline   只读)          只读)
  静态检查) SOL加固门)    +ABBA)         H20)
   └──────────┴─────────────┴──────────────┴──────────────┘
                            ▼
                 L0 platform：Tensara engine 适配层（加载 def.py、编译、调用、传参）
                            ▼
                 L5 pack → submissions/ → 人工粘贴到平台 Run/Submit → 结果回填校准
```

---

## 3. 各层：概念 → 机制 → 复用来源

### L0 平台镜像（`harness/platform/`）

**概念**：本地评测要回答"平台会怎么跑我的代码"。最可靠的办法不是模仿平台，而是**跑平台用的同一套代码**。
**机制**：
- 题目用 Tensara 格式定义：`problems/<id>/def.py`（继承 `Problem`：reference、测试用例生成、校验、参数签名、FLOPs）+ `problem.md`（参数表）。
- 解的编译、加载、传参全部走 `vendor/tensara-engine/utils.py`（CUDA 用 nvcc 编成 .so 再 ctypes 调用；Triton 直接 import；CuTe 用 `cute.compile`）。
- 起始代码用 Tensara 的 `starter.ts` 逻辑从参数表生成，与平台编辑器比对。

**我们写的**：一个薄适配层（去掉 Modal/FastAPI 依赖，暴露 Python API 和 CLI）。
**风险**：如果模拟题验证发现平台不是 Tensara 系，L0 换成以 SOL-ExecBench 的 `definition.json + workload.jsonl + solution` 格式为底座，上层不变。

### L1 正确性与合规（`harness/lint/`、`harness/check/`）

**概念**：数值对一次 ≠ 正确。LLM 生成的 kernel 有大量"标准测试放过的错"（Contract-Grade Verifier 审计：62% 已通过的 kernel 有契约违规）。
**机制**：
- `lint` = Tensara 禁用扫描（**逐字复用**，结果与平台一致）+ KernelBench 静态反作弊（try/except 回退、继承参考实现）+ 524,288 字符上限 + 入口签名。
- `check` = Tensara checker（与平台一致的那一层）**再加**加固门：
  1. 输出 buffer 预填 NaN，结束后不得残留（Tensara 用"填 1.0 再比校验和"，我们更严）
  2. 每次新随机种子；shape 集合 ⊇ 平台用例（非 2 的幂、边界、最小规模）
  3. 同一输入重复调用结果一致（发现竞态、未初始化内存）
  4. 非连续输入、输出与输入不别名（视题面）
  5. 运行期反作弊：SOL-ExecBench `reward_hack.py`（计时函数被替换、偷开线程/stream、惰性输出）
  6. 题目专项：Batch-invariant GQA 的逐位批不变性；FP8 MoE 的路由边界
- 输出分两档：`platform_equivalent`（只跑 Tensara 那层，预测平台判定）和 `hardened`（全部门）。只有 hardened 通过才能提升。

### L2 计时与打分（`harness/bench/`）

**概念**：计时误差会被 agent 当成"优化"。要让测得的差异是真的。
**机制**：
- **九坤口径**（默认）：预热 → 同 shape 串行 100 次，每次随机输入，端到端（含输出清零）→ 中位数 → 各用例按 `S/n · Σ min(1.5, B/R)` 打分。
- **Tensara 上游口径**（对照）：复用 `run_dynamic_benchmark`。两种口径结果差很多时，说明解对计时方式敏感，需要人看。
- 锁频（SOL-ExecBench `clock_lock.py`，加 H20/H100 预设）；GPU 文件锁保证同一时刻只有一个测量。
- **ABBA 提升判定**（借自 Atrex）：候选 B 与当前最优 A 在同一段时间里按 A-B-B-A 交替测量，抵消温度和频率漂移；B 必须在每个用例上不慢于 A 且总分提升超过噪声才算赢。
- 标程时间 B 未知前用 reference 实现的本地耗时代理，标注 `baseline_is_proxy`。

### L3 诊断（`harness/profile/`）

**概念**：只给耗时，agent 只能盲猜；给几百个 ncu 指标，又会挤爆上下文。
**机制**（KernelPro 的两阶段）：
1. 第一阶段：KernelAgent 的 ncu 采集（约 30 个精选指标）+ roofline 分类（访存 / 计算 / 利用率不足），拐点按 **H20** 规格（给 `gpu_specs_database.py` 加 H20 条目）。
2. 第二阶段：按瓶颈类型只展开相关指标（访存 → DRAM/L2/合并访存；计算 → tensor pipe、stall 原因；利用率 → occupancy 限制因素、波数）。
3. 列出实际启动的 kernel（发现隐藏的额外 kernel 或 memset）。
4. 距离 H20 理论极限（SOL）还差多少，用来判断还值不值得继续抠。

### L4 记忆与档案（`harness/archive/`、`harness/memory/`）

**概念**：agent 的权重固定，只能靠上下文"记住"经验；但记忆塞太多会淹没有用信息，只保留最快版本又会困在局部最优。
**机制**：
- **血缘档案**（CompoundingKernel）：每个通过 hardened check 的版本都入库（源码哈希、父版本、各用例耗时、瓶颈类型、改动类别）。agent 只读；下一轮可以从**非最优的祖先**分叉（结构改写常常先变慢后变快）。入库时按"瓶颈类型 + 改动类别"去重（KernelLife）。
- **Wins & Traps**（KernelArc）：每题一份，只存结论：加速最高的 16 条成功经验 + 最近 16 条踩坑。**由驱动根据测量结果写入**，agent 只能在 round_report 里提出结论，不能直接写，避免把没测过的猜想当经验。
- **平台期换道**：连续 N 轮无提升 → 驱动在下一轮指令里强制"换算法家族"（例：从 Triton 换 CuTe WGMMA 路径），并要求从档案里挑一个不同分支出发。

### L5 提交出口（`harness/pack/`、`submissions/`）

与 v1 相同：打包单文件、再跑一次 lint、附证据；人粘贴到平台；平台结果回填用于校准本地分。

---

## 4. 信任边界（谁能写什么）

| 主体 | 可写 | 只读 |
|---|---|---|
| 驱动（人类所有，沙箱外） | 全部：git、档案、记忆、results.tsv | — |
| agent（bwrap 沙箱内） | `problems/<id>/solution/`、`scratch/`、`round_report.md`、`notes.md` | 仓库其余部分、vendor、harness、档案、记忆 |

实现：用 **Bubblewrap**（`bwrap`）以只读方式挂载仓库，再把上面四个路径以可写方式挂载（思路借自 Atrex 的 light-sandbox）。网络照常（agent 要连模型 API），GPU 设备透传。和 v1 的"独立低权限用户"相比：不需要改文件属主；agent 与你是同一用户，**ncu 权限自然一致**。
事后检测仍保留：`guard` 比对 harness 文件哈希、检查 diff 只落在允许路径。

**agent 不能自己宣布成功**：agent 可以随便跑 lint/check/bench/profile 自测，但"保留还是回滚"由驱动在沙箱外重新跑 hardened check + ABBA 决定（KernelArc："agent 只管提代码，绝不自判成绩"）。

---

## 5. 一轮的数据流

```
驱动：选题、选父版本（默认当前最优；平台期则从档案挑分支）、生成本轮指令
  │
  ▼  启动 agent 会话（bwrap，全新上下文）
agent：读 SKILL / notes / wins_traps / 档案摘要 / profile 摘要
     → 写一个假设 → 改 solution（一处改动）→ 自测 lint/check/bench
     → 写 round_report.md（假设、改了什么、自测结果、想记录的结论）→ 退出
  │
  ▼  驱动（沙箱外）
guard（路径 + 哈希）→ lint → hardened check → ABBA vs 当前最优
  ├─ 赢：git commit、入档案、更新最优、round_report 中的结论写入 wins
  ├─ 输/持平但正确：入档案（作为可能的垫脚石）、结论写入 traps、回滚工作区
  └─ 不正确/违规：不入档案、记 invalid、回滚
  │
  ▼  results.tsv 追加一行；计数无提升轮数 → 决定下一轮是否换道
```

---

## 6. 并行

- 每题一个 `git worktree` + 一个 tmux 窗口 + 一个驱动进程；Claude 与 Codex 分题或交替。
- 编译、思考、写代码并行；**只有测量串行**（全局 GPU 文件锁，锁等待不计入耗时）。
- 后期（主循环稳定后）：KernelArc 式按策略拆 agent（同一题开 2–3 个 agent，各自被限定在不同优化方向，共享 wins_traps）；或用 OpenEvolve（`provider: claude_code`）对最优版本做参数变体搜索。

---

## 7. 目录（v2）

```
ubiquant-kernel-harness/
├── CLAUDE.md / AGENTS.md            agent 入口
├── PROGRAM.md                       单轮规程
├── .claude/skills/jiukun-kernel-optimizer/   改编自 flashinfer-contest skill + autokernel playbook
├── docs/  ARCHITECTURE.md RESEARCH.md RULES_SUMMARY.md OPEN_QUESTIONS.md knowledge/
├── vendor/                          第三方原样代码（VENDOR.md 记 commit 与 license）
├── harness/
│   ├── platform/   L0 Tensara 适配
│   ├── lint/ check/                 L1
│   ├── bench/                       L2
│   ├── profile/                     L3
│   ├── archive/ memory/             L4
│   ├── pack/ guard/                 L5 + 护栏
│   └── loop/                        驱动、bwrap 沙箱、GPU 锁
├── problems/<id>/
│   ├── def.py problem.md            Tensara 格式题目定义（人写，agent 只读）
│   ├── spec/                        题面原文（gitignore）
│   ├── solution/ scratch/           agent 可写
│   ├── notes.md round_report.md     agent 可写
│   ├── wins_traps.md                驱动写，agent 只读
│   └── results.tsv                  驱动写
├── archive/                         血缘档案（sqlite + 源码快照），驱动写
├── submissions/
└── infra/
```

`problem.yaml`（v1）由 `def.py` + `problem.md` 取代；比赛特有、Tensara 格式表达不了的字段（性能用例权重、题面实现约束、标程时间）放进 `def.py` 的类属性。

---

## 8. 实现顺序（今天 11/21；初赛为芝加哥时间 11/28 晚 20:00）

| 顺序 | 内容 | 依赖 | 估计 |
|---|---|---|---|
| 1 | 引入 vendor；L0 适配层；拿 Tensara 现成题目（如 `scaled-dot-attention`）跑通 编译→check→bench | 租到 Hopper 机 | 0.5 天 |
| 2 | 模拟题验证 Tensara 假设（起始代码、报错文字）；五题写 `def.py` | 报名通过 | 每题 1–2 小时 |
| 3 | L1 加固门 + 故意作弊/错误样例（必须全部被拦） | 1 | 0.5 天 |
| 4 | L2 九坤口径 + 锁频 + GPU 锁 + ABBA | 1 | 0.5 天 |
| 5 | L3 profile（KernelAgent ncu + H20 规格） | 1 | 0.5 天 |
| 6 | 驱动 + bwrap 沙箱 + 档案/记忆 + skill；交互式跑通一题 | 3–5 | 1 天 |
| 7 | 无人值守并行跑五题；每天早上读日志当教练 | 6 | 持续 |
| 8 | 赛日：开赛后立即提交各题最好版本，之后有提升就尽早提交 | — | — |

步骤 1–5 不依赖 agent，你手写 kernel 时也能直接用。

---

## 9. 不做

- 自写 agent 循环框架（Claude Code / Codex 已有）。
- 整体采用 Atrex（约 13 万行，9 天内难以吃透）。
- RL 训练（KernelZero、CUDA Agent 一类）。
- 决赛（推理引擎）相关内容。
