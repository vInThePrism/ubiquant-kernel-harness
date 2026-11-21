# bench — L2 计时、打分、提升判定

**复用**：SOL-ExecBench `clock_lock.py`（加 H20/H100 预设）、`timing.py`（CUDA event / CUPTI、按 L2 大小清缓存）；Tensara `run_dynamic_benchmark`（对照口径）。**自写**：九坤口径、打分、ABBA。

## 口径
- **jiukun**（默认，按 FAQ）：预热 → 同 shape 串行 100 次，每次随机输入，端到端（含输出清零）→ 中位数。
- **tensara**（对照）：上游的均值 + 变异系数收敛。两种口径差异大 → 解对计时方式敏感，需人看。
- 清零/分配是否计入等细节待模拟题确认（`docs/OPEN_QUESTIONS.md`）。

## 打分
`score = S/n · Σ_j min(1.5, B_j / R_j)`，四舍五入 4 位。B 取 `def.py` 的 `baseline_ms`；缺失时用 reference 本地耗时代理，输出 `baseline_is_proxy: true`。

## 提升判定（ABBA，思路借自 Atrex）
候选 B 与当前最优 A 在同一时段按 A-B-B-A 交替测量，抵消温度、频率漂移。B 赢的条件：每个用例不慢于 A（容许噪声），且总分提升超过噪声估计。只有驱动调用这一步。

## 稳定性
- 全局 GPU 文件锁：同一时刻只有一个测量；锁等待不计时。
- 尝试锁频，失败则记录"未锁频"；记录 GPU 型号、时钟、温度、驱动与库版本。

## 输出
`{"mode": "jiukun", "cases": [{"name":..., "median_ms":..., "iqr_ms":..., "ratio":...}], "local_score":..., "baseline_is_proxy": bool, "env": {...}}`
