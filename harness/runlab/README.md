# runlab — Run 实验室（B 轨核心手段）

平台 Run 只用小 sample 检查正确性，但会显示 stdout（含 device `printf`）。模板在第一次调用 `solution()` 时自行分配**真实尺寸**缓冲区，给多个变体计时并打印 `LAB ...` 行，然后照常回答 sample。一次 Run 能测几十个（变体 × 尺寸），而一次 Submit 只测一个。

| 文件 | 说明 |
|---|---|
| `cuda_lab.cu` | CUDA 模板（示例为 gemm-relu）：变体表 + CUDA event 中位数 + 每次换输入 + 可选冲 L2 + NaN 预填对照误差 + `cudaFuncGetAttributes` / occupancy |
| `triton_lab.py` | Triton 模板（示例为 gemm-relu）：用 `triton.testing.do_bench` 计时，打印 `n_regs` / `n_spills`；源码不出现被禁的库名（已用 Tensara 静态检查函数测过） |
| `parse.py` | `parse_lab_stdout(text)` → 记录列表；`lab_table()` → {变体: {尺寸: 中位数 us}} |

用法：改变体 → `python -m harness.platform_exec run ... --file harness/runlab/cuda_lab.cu` → 把返回 JSON 里的 `stdout` 交给 `parse_lab_stdout`。

注意：
- **只用于 Run，不得用于 Submit**（Submit 前把 `RUNLAB_ENABLE` 设为 0/False 或用干净的正式文件）。
- 单次评测上限 5 分钟：模板有 200 秒预算，超出后跳过剩余测量。
- Triton 版的 do_bench 内部会用到框架自己的 CUDA event；用 Run 做性能测量本身也是主办方未明说的用法，正式赛前应确认（见 `docs/OPEN_QUESTIONS.md`）。
- 本机无 nvcc：`cuda_lab.cu` 只通过了 clang 的 CUDA 语法检查（host + sm_90 device），未实际运行。
