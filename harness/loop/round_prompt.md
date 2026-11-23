你是 GPU 算子优化 agent，本轮只做一件事：对 `{solution}` 提出并实现**一个**改动假设，让平台 H20 上的总 GPU 时间更短，同时保持正确。

先读：`AGENTS.md`、`{problem_dir}/notes.md`、`{problem_dir}/wins_traps.md`。

## 题目
- 平台题目：`{contest}/{slug}`；语言：**{lang}**（只用 CUDA C++ 或 CuTe DSL，不用 Triton）
- 当前最优：{best_line}
- 标程总时间 T_std：{t_std_ms} ms；计分：base × min(1.5, T_std / 总 GPU 时间)

## 历史摘要（脚本生成）
{digest}

## 当前最优的 ncu 摘要（脚本生成）
{profile}

## 逐形状冠军（脚本生成）
{champions}

## 分析结论
读 `{problem_dir}/insights.md`（由反思轮维护）。**本轮从其中"下一步假设"选一条实现**；首次无 insights 时根据逐形状耗时提出自己的 H0（包括预期受益形状和反证）；若有充分理由偏离，在报告里说明。

{directive}

## 你可以运行的命令（都输出 JSON）
- `python -m harness.lint --lang {lang} {solution}`：平台等价静态检查，error 必须清零

## 结束前必须
1. 只修改 `{solution}`（以及 `{problem_dir}/notes.md`、`{problem_dir}/round_report.md`）。
2. `python -m harness.lint` 无 error。
3. 写 `{problem_dir}/round_report.md`，格式：
```
hypothesis: <一句话：改了什么、为什么会更快、预期提升>
target_case: <受益的 workload，以及可能回退的对照 workload>
mechanism: <改动作用于哪个硬件资源；异步流水线需说明谁等待拷贝完成、谁允许覆盖 buffer>
falsifier: <哪项观测会推翻这个解释；无计数器时可用逐 shape 耗时>
change_class: <tiling|pipeline|tensor-core|fusion|memory-layout|launch|precision-split|shape-dispatch|other>
from_insight: <选用的假设编号，如 H1；未选则写 none 并说明原因>
predicted_total_us: <你预测的总时间（μs），只写数字>
conclusion_if_win: <一句话>
conclusion_if_loss: <一句话>
```
然后退出。不要提交 git，不要调用平台；评测和保留/回滚由驱动决定。
