# lint — L1 静态检查

**复用**：Tensara `reject_forbidden_patterns`（逐字，与平台判定一致）；KernelBench `kernel_static_checker.py`（反作弊模式）。

## 检查项
1. **平台等价层**（Tensara）：CUDA 禁 Thrust / `std::sort` / `std::stable_sort` / `qsort`；Python 系 AST 扫描禁 `tl|torch .sort/.topk`、`eval/exec/open/__import__`、`importlib`、`subprocess`、`os.system/popen/spawn*/exec*`、CuPy；以及**不去注释**的 `torch.` / `import torch` / `exec(` 检查。
2. **加严层**：KernelBench 的 try/except 回退、继承参考实现后 `pass`；自定义 CUDA stream；
3. 入口签名与 `def.py` 参数表一致；源码 UTF-16 code unit 数 ≤ 524,288。

## 输出
`{"ok": bool, "platform_equivalent_ok": bool, "violations": [{"layer": "platform|strict", "rule": str, "line": int, "text": str}]}`

lint 通过不代表满足题面实现约束（融合方式等）。
