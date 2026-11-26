# selu notes

## r2 (2026-11-26)
- Parent eae71138fea9, 393.0 μs. Biggest gap: 8192x8192, 149.5 μs vs a 133.5 μs bound.
- Change: pulled the 8192x8192 template args out into `BigVectors` (@sweep 2,4,8) and `BigRotationMiB` (@sweep 24,32,40,48) — 12 combinations, screened on case 4.
- Kernel code is unchanged, so correctness is the same as the parent.
- If the sweep is flat, next try evict_first loads / .cs streaming stores, or a persistent grid-stride kernel.

## r3 (2026-11-26)
- Parent eae71138fea9, 393.0 μs. The r2 knob sweep was flat, so this round tries a structural cache-policy change.
- Added global `LoadHint` (@sweep 0,1,2: cg / cs evict-first / nc+L2::256B), `StoreHint` (@sweep 0,1: default / .cs) and `UseWindow` (@sweep 0,1: persisting output window). 12 combos, full suite.
- The defaults (0,0,1) behave exactly like the parent. Math is unchanged, so correctness is unchanged.
- If flat: selu is at the practical HBM ceiling, so deprioritize it.

## r4 (2026-11-26)
- Parent eae71138fea9, 393.0 μs. Tiling and cache-hint sweeps were flat, so this round tries the remaining structural idea: a persistent kernel.
- Added `selu_persistent`: grid = SMs×BlocksPerSM. Each CTA walks tiles grid-stride with the same tail-first rotation and prefetches tile k+1 before it stores tile k. It uses __launch_bounds__(256, BlocksPerSM).
- Sweep: UsePersistent{0,1} × BlocksPerSM{4,8} × PersistVectors{1,2}. UsePersistent=0 reproduces the parent exactly. Math is unchanged.
- If persistent is flat or worse: selu is at the HBM ceiling (~89% on 8192²), so stop spending rounds on it.

## 本轮 H0 (2026-11-26)
- insights.md 不存在；父代 eae71138fea9，总计 392.99 μs。
- 单一假设：两条激活路径均删除近零三阶修正，直接使用原有指数结果，降低指令与临时值成本。
- 容差 atol=8e-5，预计指数相减近零绝对误差约 1e-7–1e-6；仍需远程完整正确性验证。
- 分派、访存、旋转、窗口、向量宽度均未调整，无调度参数扫描。
- 逐用例预测 39.6/58.0/66.7/76.3/147.4 μs，总计 388.0 μs；全套筛选。
- lint 无违规；preflight --check-only checked，rules 为空；未本地编译或 GPU 测试。
- 反证：指令减少后计时仍持平或回退，说明实际内存吞吐占主导；正确性失败立即回滚。

## 本轮 H0：区间多项式 (2026-11-26)
- insights.md 仍不存在；父代 eae71138fea9，392.99 μs。
- 向量 activate 在 x≥-1 时使用七阶 expm1 Taylor 多项式；正值保持线性，x<-1 保留原指数，标量回退不变。
- [-1,0] 截断误差乘负半轴系数≤4.37e-5，小于 atol=8e-5；需远程检查浮点实现与完整正确性。
- 单一假设是区间内用 FMA 替代 SFU；分派、tile、窗口、旋转均不变，无参数扫描。
- 预测五例 39.8/58.3/67.1/76.8/148.5 μs，总计 390.5 μs，全套筛选。
- lint 无违规；preflight --check-only checked、rules=[]；未编译或运行 GPU。
- 若正确但无收益，说明分支/FMA 成本或实际 HBM 吞吐限制抵消了指数替换收益；查看远程 SASS 区分。

## 本轮 H0：CTA 跨步访存 (2026-11-26)
- insights.md 不存在；父代 eae71138fea9，392.99 μs。
- 唯一改动：向量索引改为 tile_base+threadIdx.x+j*Threads，每轮各 warp 访问相邻地址。
- 假设减小瞬时请求覆盖范围并减少地址运算；没有计数器，不能视作已证明的带宽瓶颈。
- 数学、完整 tile 覆盖集合、128-bit 对齐、标量尾部、分派和所有调度常量保持不变。
- 预测五例 39.8/58.3/67.1/76.7/148.6 μs，总计 390.5 μs，全套筛选。
- lint ok、violations=[]；preflight --check-only checked、rules=[]；未编译或运行 GPU。
- 任意正确性失败立即否定；若总计≥392.99 μs，否定访存次序有净收益的假设。
