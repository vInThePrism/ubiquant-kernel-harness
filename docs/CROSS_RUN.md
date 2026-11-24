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

## 2. 经验图（KOPE 的 Experience Graph Memory）——`harness/experience`

**基础概念。** 优化过程是一棵树：同一个父代可以分出多次尝试，某个决策好不好，往往要看它的后代才知道。只看最近几轮的线性日志会丢掉三类信息：分支（试过但没保留的方向）、条件（对部分 shape 有效）、跨运行的历史。KOPE 把每次尝试记成「决策 → 结果」节点，保留顺序和分支，再在固定 token 预算下检索。

**本仓库的实现：**
- **节点**：`archive/rounds.jsonl` 里每一轮测过的候选，覆盖**所有题目、比赛、模式和运行**。以前 `load_state` 按比赛过滤，正式赛会看不到练习赛的历史；现在经验图跨这些边界。每个节点带：改动类别、假设、决策、状态、分 shape 时间、源码路径、失败目录、schedule 机制标签。
- **边**：父代 → 子代。父代只在**同一测量口径**下才计算 Δ%（总时间和每个 shape），避免把不同 GPU 或不同计时协议的数字混在一起。
- **跨运行**：新运行的 baseline 和上一运行保留的版本是同一份源码（sha 相同），会被视为同一个设计点，所以血缘和分支能接到上一次运行。
- **检索**：
  1. 精确过滤：语言相同，且同一题目或 schedule 机制标签有交集；
  2. 排序：同题优先，其次是保留下来的大幅提速、失败、条件性结果和明显退步，再加时间新近度；
  3. 按段打包进 token 预算（默认 1800，`--experience-budget`），用不完的预算顺延到下一段：

| 段 | 预算 | 内容 |
|---|---|---|
| 血缘 | 25% | 当前父代往上每一步的实测效果 |
| 未保留的分支 | 25% | 从当前父代及其祖先出发试过、没被保留的方向（含失败） |
| 条件经验 | 20% | 部分 shape 变快 ≥3%、部分变慢 ≥3% 的改动 |
| 失败 | 15% | 保留下来的失败 kernel |
| 跨题迁移 | 15% | 其他题里机制相同的保留解或条件经验 |

- 每条都附**源码路径**，驱动会把这些文件放进 agent 的工作区。agent 读的是代码和分 shape 数字，不是摘要。
- 命令：`python -m harness.experience retrieve --problem SLUG [--budget N]`、`python -m harness.experience stats`。

一个例子（`tests/test_cross_run.py`）：练习赛里「KV 切 16 段」让长上下文 -20%、短上下文 +10%，在它基础上试的 32 段反而变慢，提前释放 page 则算错。到了正式赛，agent 看到的是：

```
### 当前父代的血缘
- [keep -14.0%] attn/2 tiling: split KV into 16 segments for long contexts
    分 shape: ctx=32k:-20% ctx=1k:+10%
### 从当前父代及其祖先出发已经试过、未被保留的分支
- [失败 Wrong Answer] attn/4 pipeline: free pages before the warp finishes
    源码: archive/failures/attn/4
- [discard +4.7%] attn/3 tiling: split KV 32 ways
    分 shape: ctx=32k:+3% ctx=1k:+9%
```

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
