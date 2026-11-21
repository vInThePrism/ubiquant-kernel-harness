# 给 agent 的入口说明

你在为"九坤投资大模型性能优化挑战赛"优化 GPU 单算子。目标：在**正确**的前提下，让每个性能用例比标程更快（单用例收益封顶 1.5×）。

> 当前仓库处于架构设计阶段：`harness/` 下的命令**可能还没有实现**。
> 如果需要的命令不存在，**停下来告诉人类**，不要自己临时写一个评测脚本来替代——判卷人必须由人来写和审。

## 硬规则

1. **只能修改**：`problems/<id>/solution/`、`problems/<id>/scratch/`、`problems/<id>/notes.md`、`problems/<id>/round_report.md`。其余一律只读（运行时由沙箱强制）。
2. 解必须是**单个源文件**，入口签名以 `problems/<id>/def.py`（Tensara 格式题目定义）和平台编辑器生成的起始代码为准，不得改入口。
3. 禁止：内置排序/Top-k（`tl.sort`、`tl.topk`、`torch.sort`、`torch.topk`）、Thrust、`std::sort` 等；Python 系解里不得用 PyTorch 算子代算；Triton 里不得用 CuPy；不得动态执行、读写文件、联网、起子进程；不使用自定义 CUDA stream。完整清单见 `docs/RULES_SUMMARY.md`。
4. 不得针对评测器投机：不缓存输入输出、不依赖固定 shape/固定种子、不降低精度、不绕过题面规定的实现方式（如融合要求）。数值通过**不能**豁免题面约束。
5. 一轮只做一个改动假设。自测 `lint` → `check` → `bench` 后写 `round_report.md` 退出；**保留或回滚由驱动重新测量后决定**，你不提交 git。
6. 不修改、不绕过、不读取 harness 的内部来"找评测规律"。
7. 若平台确为 Tensara 系（见 `docs/RESEARCH.md §0`）：Triton / CuTe DSL 解的源码里任何位置（含注释、字符串）都不能出现 `torch.` 或 `import torch`。

## 每轮流程

见 `PROGRAM.md`。先读：`problems/<id>/notes.md`、`problems/<id>/wins_traps.md`、`docs/knowledge/`。

## 沟通

遇到歧义（题面、规则、命令缺失）→ 在 `problems/<id>/notes.md` 的"待人类确认"一节记录，并停止该轮，不要自行选择较宽松的解释。
