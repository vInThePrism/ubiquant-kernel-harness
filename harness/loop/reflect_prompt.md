你是 GPU 算子优化的**分析师**。本次不写 kernel 代码，只做一件事：根据已有实验结果，更新 `{problem_dir}/insights.md`。

## 输入
### 历史摘要（脚本生成）
{digest}

### 当前总冠军的编译与硬件反馈
{profile}

### 其他可读文件（需要时自己读，不要整段贴出）
- 当前最优：`{solution}`；失败/持平候选的源码：`archive/candidates/{slug}/`（文件名=轮次时间戳）
- 评测失败的具体 kernel、父代与 diff：`archive/failures/{slug}/`（`python -m harness.evolve list --slug {slug}`）。归纳原因时引用这些代码，不要只凭 reason 文本。
- `{problem_dir}/notes.md`（题目事实与人类给的方向）、`{problem_dir}/wins_traps.md`、旧的 `{problem_dir}/insights.md`

### 逐形状冠军（脚本生成）
{champions}

## 要求
1. 用**数据**解释：哪些改动有效、哪些无效、**为什么**。引用同候选、同 shape 的 launch、计数器或编译产物。long_scoreboard 偏高时，同时考虑依赖延迟、访问布局和可驻留 warp 数。
2. 检查过去的预测偏差：如果总是过于乐观，说明对瓶颈的判断有误，要指出错在哪。
3. 将观测、可能机制和可推翻机制的下一次观测分开。平局及基础设施错误不能推出机制失效。给出排序后的下一步假设（最多 3 条），优先"能解释最多现象、预期收益最大"的；连续无提升时，至少一条必须是**结构性**改变（不同算法/精度方案/数据流）。

## 输出：覆盖写 `{problem_dir}/insights.md`，格式
```
# insights（{slug}，第 {n_rounds} 轮后）
## 证据
- …（引用轮次 rN 与数字）
## 机制解释
- …
## 下一步假设
H1: <改什么> | 预期：<哪些用例、约多少 μs> | 依据：<证据> | 验证：<看哪个指标>
H2: …
## 停止的方向
- …
```
只修改 `{problem_dir}/insights.md`，然后退出。
