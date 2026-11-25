# 跨运行的知识积累：参考代际 + 经验图 + 平台探针

对应课件第 16 页。专用 kernel agent 的通病是：每次运行都从同样的知识起步，后面的迭代大多只是在早期定下的架构里微调。
第 15 页（`docs/SELF_EVOLUTION.md`）让**工具**记住「以后怎么检查这类问题」。本页的三样东西让**优化过程**记住「上次做到哪里、哪些设计试过、结果如何」。模型权重不变，所有记忆都在仓库里。

## 1. 参考代际（ForgeKernel 的 promote / seal）——`harness/promote`

**基础概念。** 「参考」是下一轮必须超越的版本。ForgeKernel 的做法是：一个 kernel 通过正确性和性能验证后，被提升为下一代的参考；同时分析它*为什么*快，把验证过的架构决策沉淀下来，而不是让下一轮模仿源码。

**本仓库的实现：**
- 驱动保留一个候选（`decision == keep`）后，`promote()` 检查它是否比**同一测量口径**下的上一代快过噪声下限（1.5%）。是的话写入 `archive/references/<题>/g<k>/`：
  - `kernel.cu`：原样源码；
  - `reference.json`：总时间与分 shape 时间、后端和测量口径；
  - `decisions`：从 schedule 读出的架构决策，相当于 ForgeKernel 的 M0 层（算法划分、tile、CTA、角色、pipeline 的 stage/拷贝方式/每 stage 字节、smem、smem 限制下的 CTA 上限）；
  - `validated`：相对上一代**改了哪些决策**，以及**实测的分 shape 效果**。`helped` / `hurt` 列出变快和变慢的 shape，就是这条决策的适用条件。同时改了多个字段时，会明确标成「联合效果，不能归因到单个字段」，不会编造归因；
  - `hardware`：同一候选的 ptxas 资源、profiler 瓶颈类别和关键计数器；
  - `claimed_mechanism`：agent 自己写的解释，只记为说法，不当作结论。
- 没超过噪声下限的保留，仍然更新解文件，但不新开一代。这与 ForgeKernel「代际增益落入噪声就停止链条」的规则一致。
- 每轮编码 prompt 都带上「参考代际」段：当前参考、历代已验证的决策及其适用条件、下一代目标，并明确说明**架构决策可以推翻**：测量表明瓶颈来自结构本身时，可以改 tile、角色、stage。
- 新的一次运行（例如从练习赛换到正式赛）在 baseline 时，如果这个测量口径下还没有参考，会把起点建为第 0 代。

## 2. 经验图（KOPE，arXiv 2608.25570）——`harness/experience`

按论文原文实现（方法见原文第 2–4 页）。偏离论文的地方都在下面标出。

**基础概念。** 优化过程是一棵树：同一个父代可以分出多次尝试，某个决策好不好，往往要看它的后代才知道。KOPE 每轮迭代写成 `z = R(s, M)`（检索）、`C = I(s, z; B)`（在预算 B 下组装 prompt）、`a = π(C)`（agent 给出候选）、`y = E(a)`（编译、验证、计时）、`M' = U(M, s, a, y)`（写入记忆）。模型参数不变，变的是外部记忆和每轮提供的上下文。任务结束后记忆保留，下一个任务从这份记忆继续。

**双写（Dual representations）。** 每次尝试（包括编译失败、lint/规则拦截、算错和变慢）都写两份：
- `archive/experience/cases/<题>/<ts>.json`：结构化 Case，是事实来源。字段对应论文：算子与输入场景（`operator`、`scene`）、优化思路（`thought`、`thought_id`、`layer`）、前后代码（`code_before`、`code_after`，存路径）、编译或运行反馈（`feedback`）、正确性（`correct`）、绝对加速比 `speedup`（本 session 的 baseline 时间 ÷ 本次时间，算错记 0）、置信度 `confidence`、`session`、`step`、`prev_case_id`。
- `archive/experience/journal/<题>.md`：只追加的叙述，包括策略、代码改动、验证状态、测量值，以及 agent 的解释（标为说法）。
- 已有的旧 `rounds.jsonl` 可以用 `python -m harness.experience backfill` 一次性转成 Case。驱动首次写 Case 时也会自动补齐。

**图。** 边 (u, v) 表示尝试 v 从 u 的优化状态出发。每个 Case 只有一个 `prev_case_id`，所以整体是一片森林；边只记录血缘，不代表因果。同一份源码在新一次运行中被重新测成 baseline 时，前驱指向上一运行里产生它的 Case，`r` 记为 1（不同测量口径之间不比时间）。这样练习赛的历史能接到正式赛。

**effect 标签**（论文阈值）：`r_v = a_v / a_prev(v)`（根节点或前驱非正时 r=1）；r ≥ 1.05 为 effective，1 ≤ r < 1.05 为 partial，0.85 ≤ r < 1 为 ineffective，r < 0.85 为 negative。正确性是单独字段，算错的 Case 的 outcome 记为 `incorrect`，编译、lint 或规则未通过记为 `invalid`。

**排序**（论文公式）：`d(v) = 0.5·r_v + 0.5·0.7·Σ_{u∈succ(v)} d(u)`，叶子节点 `d(v) = r_v`。每个 outcome 桶内按 `d(v)·c_v` 排序。如果一个决策本身只小幅提速，但它的后代都很好，它也会被排上来。这是检索启发式，不是因果贡献估计。

**相关性池**：精确过滤按算子、优化层级、thought id、outcome label。分三级：
- 3 级：从当前 incumbent 或其血缘出发的分支；
- 2 级：同算子，且 thought id 或层级与血缘相同，或者决策时 profiler 诊断类别与当前 incumbent 相同（对应论文「查询随最新诊断变化」）；
- 1 级：同算子的其他 Case。

`thought_id` 是改动类别加上假设的前几个实词，数字归一成 n，所以「split KV 16」和「split KV 32」算同一个思路。层级按 AGENTS.md 的优先级划分：algorithm / data-movement / tensor-core / schedule / launch。

**组装（Active Context Management and Injection）**：
- `B_k = max(0, W − S − G − R)`。默认 W=200k（`--context-window`），S = 16k + AGENTS.md 的 token 数，G=32k，R=24k。
- hot 负载 H 是本轮 prompt 加参考代际段。H > B_k 时本轮不注入经验，并在 prompt 里写明原因。
- warm 最多 Q_w（默认 3000，`--warm-cap`）：先放当前 incumbent 的血缘，再在 effective / negative / incorrect / partial / ineffective / invalid 各桶间轮流取，每桶内按（相关级别、是否覆盖当前目标 shape、d·c）排序。
- cold 在剩余容量里最多 Q_c（默认 1200，`--cold-cap`）：其他算子中 schedule 机制或诊断类别相同的 effective / negative / incorrect Case。
- 每轮重建，查询随当前 incumbent 和它最新的诊断变化。

**与论文的差异（如实说明）：**
- 跨任务迁移：论文用语义检索（ReMe 的 Journal 和程序性摘要），本仓库没有 embedding 索引，改用 schedule 机制标签和诊断类别做词法匹配，注入文本里也这样标明。没有实现 ReMe 的程序性摘要（procedural digests）。
- 扩展：Case 额外保存分 shape 的 r（`case_speedups`）。本比赛一个决策常常对长上下文有效、对短上下文有害，只看总时间的 r 会丢掉这个条件。
- 置信度 c_v 的取值是本仓库的启发式（论文没有给出定义）：keep 为 1.0（已按噪声余量确认），编译或正确性结论为 0.9，单次测量为 0.7，筛选淘汰为 0.6，配对复测不一致为 0.4。
- Q_w、Q_c 是固定配置（论文同样固定，并说明在线学习这两个上限不在其实现范围内）。

**论文的证据边界**（引用时注意）：在 Ascend 910C、53 个算子、GLM-5.2 下，主动上下文管理让通过率从 60.0% 升到 84.6%，token 消耗从 15.9B 降到 1.113B；Experience Graph Memory 让通过率从 55.2% 升到 84.6%，412 个配对用例上几何平均加速 1.434×。每种配置只有一次存档运行，没有估计运行间方差；它们也是 NPU 上的结果，不能直接推到 H20。

命令：`python -m harness.experience retrieve --problem SLUG`、`stats`、`backfill`。

## 3. 平台探针（ForgeKernel 的「GPU probe 认证的硬件机制」）——`harness/probe`

ForgeKernel 知识库里的条目，必须先由真实 GPU 上的探针认证。本仓库的第一个探针用来回答一个待确认的问题：平台编译出的代码里有没有 sm_90a 特性。

- `inject()` 包装任意 CUDA 解：原入口改名，新的 `solution()` 在第一次调用时打印一份报告，然后原样转发所有参数，所以 Run 照常回答 sample。
- 报告内容：实际运行代码看到的 `__CUDA_ARCH__`、`__CUDA_ARCH_FEAT_SM90_ALL`、`__CUDA_ARCH_SPECIFIC__`；guard 内的 `wgmma.fence` 是否真的执行；host 端的 nvcc 版本和 `__CUDA_ARCH_LIST__`；`cudaFuncGetAttributes` 的 binary/ptx 版本；runtime、driver 版本和设备型号。
- 本地用 nvcc 13.0.88 在三种可能的平台编译方式下验证过都能编译：`-arch=sm_90`、`-arch=sm_90a`、`-gencode arch=compute_90a,code=sm_90a`。`wgmma.fence` 只出现在 compute_90a 的 PTX 里，所以报告能区分这几种方式。
- 结果写入 `docs/knowledge/facts.json`：每条事实标为 certified 或 refuted，附原始输出行作为证据。旧值保留在 `history`，后来的结果推翻它时不会抹掉证据。agent 每轮都能读到这个文件。

```bash
# 在你自己的机器上（已 python -m harness.platform_exec login）：
python -m harness.probe run --contest <正式赛 slug> --problem <任一已开放的 CUDA 题>
# 或手动在网页 Run，把 stdout 存成文件：
python -m harness.probe build --file problems/<题>/solution/solution.cu -o /tmp/probe.cu
python -m harness.probe ingest --stdout-file run_stdout.txt --contest <slug> --problem <题>
```

报告怎么读：
- `feat_sm90_all=1 wgmma_fence_ran=1`：平台的编译产物带 sm_90a 特性，可以走 wgmma + setmaxnreg（代码仍要加 guard）。
- `feat_sm90_all=0`：平台用的是 `-arch=sm_90` 这类编译方式，guard 内的 wgmma 会被跳过，结果会算错。tensor core 路径改用 `mma.sync`（sm_80+）或 CuTe DSL。
