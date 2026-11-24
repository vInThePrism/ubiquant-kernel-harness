# gemm-relu（练习赛 B：GEMM with Bias and ReLU）笔记

## 已确认的事实（2026-11-21 平台实测）
- fp32 输入；6 个用例，总计 92.3 GFLOP。T_std = 1.753 ms（≈52.7 TFLOPS，超过 H20 fp32 CUDA core 上限 → 标程用了 tensor core）。
- 榜首 1154 分 ≈ 1.52 ms ≈ 60.8 有效 TFLOPS；本账号最好 709 分（2.47 ms，Triton 3×TF32 + split-K）。
- **正确性检查极严**：除容差外，**ReLU 后零元素个数必须与参考完全一致**。
  - 单次 TF32：错（零个数差 9，最大误差 0.084）。
  - 3 项拆分（hi·hi + hi·lo + lo·hi）全部串在一个 tensor-core 累加器里：仍错（差 1，最大误差 0.0027，大值处系统性偏负）→ **Hopper tensor core 累加有截断**。
  - 每个 K 块的部分积用新累加器算，再以 fp32 加到寄存器总和（"promotion"）：**正确**。
- CUDA `#include` 白名单：`cutlass/`、`cute/` 被拒；只用 CUDA/标准库头文件。
- nvcc 13.0.2；可 `cudaMalloc` 临时缓冲区。

## 推荐路线（人给的方向）
1. **预拆分**：一个访存 kernel 把 A、W 各拆成 fp16 hi/lo 两份存入临时缓冲区（cudaMalloc 一次、跨调用复用）。总额外流量约 661 MB ≈ 165 μs。输入在 [-1,1]，fp16 hi+lo ≈ 22 位尾数，与 3×TF32 精度相当。
2. **纯 fp16 tensor-core GEMM**：3 个乘积（al·wh、ah·wl、ah·wh），每个 K 块 promotion 到 fp32 寄存器；bias + ReLU 融合在 epilogue。fp16 tensor core 吞吐约为 TF32 的 2 倍，且不用在主循环里做寄存器拆分。
3. 先用 `mma.sync.m16n8k16` + `cp.async` 多级流水做出正确版本，再上 `wgmma` + TMA（sm_90a）。
4. 小形状（B=512, M=1024 只有 32 个 128×128 tile，而 H20 有 78 个 SM）要 split-K 或更小 tile。

## 有效的思路

## 无效的思路（避免重复）
- Triton 中在主循环里做 fp16 拆分：正确但更慢（2.91–3.06 ms），寄存器转换 + 重新写回 smem 抵消了 fp16 的速度。

## 种子
- `seeds/tma_pipeline.cu`：schedule v2 示例（warp 0 TMA producer + 8 个 FMA warp，3 stage，128B swizzle）。fp32 CUDA core，速度不是目标；可作为 fp16 拆分 + wgmma 版本的流水线骨架。本地仅编译和 NumPy 下标模拟，未上 GPU。

## 待人类确认
- 平台编译产物是否含 sm_90a 特性：运行 `python -m harness.probe run --contest <slug> --problem <题>`（见 docs/CROSS_RUN.md §3），结果自动写入 docs/knowledge/facts.json。
