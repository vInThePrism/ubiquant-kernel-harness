# sol — 解析 SOL 计算器

没有 ncu 时判断"还能不能更快、瓶颈是带宽还是算力"。输入：题目（FLOPs / 最少字节公式）、每用例实测耗时（platform_exec 的输出）、H20 规格。

```bash
python -m harness.sol --problem gemm-relu --from-json archive/platform_results.jsonl --t-std-ms 2.0
python -m harness.sol --problem gemm-relu --compute-dtype tf32          # 若容差允许 TF32，看上限
python -m harness.sol --elementwise 4096x4096,8192x8192 --n-in 1 --n-out 1
```

输出每用例的 bound（memory/compute）、理论最短时间、实际 TB/s 与 TFLOPS、%SOL，以及按"总时间口径"的分数上限与当前分数。

H20 的 SM 数、时钟、带宽、L2 为实测；**各精度峰值算力是暂定值，未核实**（`specs.py` 里有 TODO 与 provisional 标记）。已登记题目：gelu、hard-sigmoid、gemm-relu；新题在 `problems.py` 里加一个 `ProblemDef`。
