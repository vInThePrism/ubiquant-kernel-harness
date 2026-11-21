# check — L1 正确性

**复用**：Tensara `run_checker`（平台等价层）；SOL-ExecBench `reward_hack.py`、`correctness.py`（加固层）。
**为什么加固**：标准测试只在少数输入上比一次，会放过大量错误（Contract-Grade Verifier 审计：62% 已通过 kernel 有契约违规）。

## 两档
- `platform_equivalent`：只跑 Tensara checker，预测平台 Submit 的正确性判定。
- `hardened`（提升门槛）：再加
  1. 输出 buffer 预填 NaN，结束后不得残留
  2. 每次新种子；shape ⊇ 平台用例（`def.py` 的 `extra_shapes`：非 2 的幂、边界、最小规模）
  3. 同一输入重复调用逐位一致（竞态、未初始化内存）
  4. 非连续输入 / 别名（视题面）
  5. 运行期反作弊：计时函数被替换、偷开线程/stream、惰性输出
  6. 专项：`batch_invariance`（同一样本在不同 batch 组合下逐位一致）、FP8 MoE 路由边界

## 输出
`{"ok": bool, "platform_equivalent_ok": bool, "cases": [{"shape":..., "seed":..., "max_abs":..., "max_rel":..., "gate": str, "ok": bool}]}`
