# lint — 源码静态检查（平台检查的严格超集）

## 目的
在提交前发现会被平台拒绝的写法。平台的检查会"误匹配注释和字符串"，所以本地 lint 也要**宁可误报**：把注释/字符串里出现的禁用名也当作违规，避免到平台才被拒。

## 输入
`problems/<id>/solution/` 下由 `problem.yaml.solution_file` 指定的单个文件。

## 检查项（来源：`docs/RULES_SUMMARY.md`，规则更新时同步）
- 排序/Top-k：`tl.sort`、`tl.topk`、`torch.sort`、`torch.topk`，及别名/重新导入
- CUDA C++：Thrust、`std::sort`、`std::stable_sort`、`qsort`
- Python 系：调用 PyTorch 算子代替 GPU 实现；Triton 中使用 CuPy
- 动态执行（`exec`/`eval`/`compile`/动态 import）、文件/网络访问、外部进程（`subprocess`/`os.system` 等）
- 自定义 CUDA stream
- 入口签名与 `problem.yaml.entry` 不一致
- 单文件字符串单元数 > 524,288

## 输出
`{"ok": bool, "violations": [{"rule": str, "line": int, "text": str}]}`

## 注意
lint 通过只说明"没踩已列明的雷"，**不代表满足题面的实现约束**（如融合方式），后者由审稿会话/人工复核。
