# check — 正确性

## 目的
判断解在**比平台公布样例更宽**的输入上是否正确。Run 过而 Submit 不过，几乎总是因为其他规模、dtype、边界或附加语义。

## 输入
`problem.yaml` 的 `correctness_shapes`（必须是 `perf_cases` 的**超集**：非 2 的幂、最小/最大边界、长度 1、不对齐尺寸、各 dtype 变体）、`tolerance`、`reference/`。

## 方法
1. 每个 shape、每次检查使用**新随机种子**（写入输出）。
2. 调用前把输出 buffer 预填 **NaN**；任何位置仍为 NaN 即失败。
3. 参考结果用更高精度（fp32/fp64）算出，按公布的 atol/rtol 比较；报告最大绝对/相对误差及位置。
4. 题目专项检查（见各题 `problem.yaml.extra_checks`）：
   - Batch-invariant GQA：同一样本单独算 vs 放在不同 batch 组合里算，**逐位一致**（具体定义待题面确认）
   - FP8 MoE：路由边界（专家 token 数为 0/1/极大）、scale 边界
5. 多次调用同一输入 → 结果一致（发现竞态/未初始化内存）。

## 输出
`{"ok": bool, "cases": [{"shape":..., "seed":..., "max_abs":..., "max_rel":..., "nan_left": int, "ok": bool}]}`
