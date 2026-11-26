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

## 本轮 H0：CTA 线程数扫描 (2026-11-26)
- insights.md 不存在；当前父代 8b9fcf17c97d，总计 392.67 μs。
- 单一改动：Threads 的 @sweep 128,256,512；256 保留原版对照，完整三组合全套筛选。
- 既有数学、缓存、持久化分支失败，当前已向量化；假设 CTA 粒度仍影响请求交错和尾波，无运行时计数器支持。
- 寄存器 26–32 且无溢出，不把本轮解释成必然提高理论 warp occupancy。
- 逐例预测 39.9/58.3/67.4/76.8/148.8 μs，总计 391.2 μs。
- 核对参考：float 输入输出，逐元素 SELU，rtol=1e-4/atol=8e-5，五个矩阵尺寸和 4x4 样例；数学路径未变。
- 三种线程数下五例均整除对应 Tile；向量对齐、旋转置换、通用尾部与标量路径保持覆盖。
- lint ok、violations=[]；preflight --check-only checked、rules=[]；未编译或运行 GPU。
- 若相对同批 256 对照无可重复净收益，保留原配置并降低继续微调优先级。

## 本轮 H1：CTA 内分组数据流 (2026-11-26)
- 父代 8b9fcf17c97d，392.67 μs；选 insights H1，仅改 8192×8192 四向量分派。
- BigLoadGroup 默认 2，@sweep 1,2,4；4 为全量预载对照，screen_case_index=4。
- 每组先加载，再计算/写回；数学、tile、线程数、旋转、窗口和地址覆盖不变。
- 假设缩短活跃值生命周期能改善调度；反向风险是缩短预取距离增加等待，或编译器重新提升加载。
- 三个分组均整除四向量；其他分派默认全量预载，样例、尾部、未对齐回退均不变。
- 参考 float SELU，rtol=1e-4/atol=8e-5，五个矩阵及 4×4 样例数学保持原版。
- 预测五例 40.16/58.56/67.65/77.10/147.90 μs，总计 391.37 μs；允许无收益或回退。
- lint ok、violations=[]；preflight --check-only checked、rules=[]；未编译或运行 GPU。
- 远程检查向量访存、实际加载次序、寄存器及 spill；若同批 1/2 相对 4 无稳定收益，停止此分支。

## 本轮 H1：分组数据流与工作量联合扫描 (2026-11-26)
- 仅改 CTA 内加载/计算/写回分组；覆盖全部向量分派，数学、线程数、旋转字节数和窗口不变。
- LoadGroup{1,2,4} × VectorFactor{1,2,4}，共九组合；后者缩放每 CTA 向量数，均标 @sweep。
- Factor=1、Group=4 恢复父代数据流；所有组合有效组长均整除向量数。
- 扩展 H1 至所有分派并联扫工作量；原单最大例预测不足 2.4 μs 门槛。
- 假设降低活跃值生命周期改善调度；风险是缩短预取距离、spill 或编译器重新提升加载。
- 五例与 4×4 样例保持原 SELU 数学；通用未对齐回退和尾部保持原实现。
- A 轨预测 398.3→395.8 μs；逐例变化 -0.20/-0.30/-0.35/-0.45/-1.20 μs，置信度低。
- 预测略超 H1 固定 tile 区间；新增工作量扫描尚无性能证据，禁止混用平台父代计时。
- 全套筛选，不设 screen_case_index；lint ok、violations=[]；preflight checked、rules=[]。
- 未运行本机编译、GPU、平台或 git 提交；由驱动选择参数并验证正确性、指令与同批耗时。

## 本轮 H2：统一 exp2 路径 + 旋转区扫描 (2026-11-26)
- 父代 8b9fcf17c97d；PlainExp2 @sweep 0,1（0 = 父代数学）；Generic/BigRotationMiB @sweep 16,48,32；共 18 个组合，全套筛选。
- 4096x7168 分派保持不变（已是 exp2 路径，旋转区固定 32 MiB），作为对照。
- 正确性：exp2 路径已在 4096x7168 上通过平台验证；近零修正保留；在 x<-22 时饱和，误差 <1e-9。
- 预测 A 轨 398.3→396.5 μs，置信度低，可能达不到 1.34 μs 门槛。
- 未采用：用 evict_last 刻意把输入尾部留在 L2 供下次调用读取，这属于针对评测循环投机（规则 3），故放弃。
- lint ok、violations=[]；未编译，也未上 GPU。

## 本轮：证据不足，暂停候选 (2026-11-26)
- 待人类确认：本轮要求实现改动，同时只允许预期省 ≥2.7 μs 的改动；现有证据不足以选出满足门槛的候选。
- insights H1 已由分组/工作量联合扫描否定全套收益，H2 路径统一也已扫描且未保留。
- 不把跨次计时差异、单次逐形状改善或拷贝下限当作新结构有收益的证据。
- 保留冠军源码；没有添加参数扫描或重复已失败分支。报告采用同口径 A 轨基线 398.3 μs。
- 后续需要同批逐形状重复测量或动态吞吐/等待证据，才能排序新的结构性假设。

## 本轮：分离复验旋转区 16 MiB (2026-11-26)
- r2 同批数据：PlainExp2=0、旋转 16/16 时，#3 -3.78、#4 -3.12 μs，但整轮记为 lose；本轮不动数学，只改旋转区。
- GenericRotationMiB、BigRotationMiB 各 @sweep 0,8,32,16（当前 16），共 16 组合，全套筛选；6144 与 7168 分派不变。
- RotationMiB=0 时 tail=0，按顺序映射 tile，覆盖不变。
- 预测 A 轨 398.3→394.8 μs；lint ok。

## 本轮旋转区复验落地
- 通用与 8192² 分派各扫描 0/8/32/16 MiB，共 16 组合，含父代 32/32 对照。
- H1/H2 后续扫描均未保留；改用上文 r2 同批逐形状证据，不宣称已证明硬件瓶颈。
- 旋转仅重排完整 tile，零旋转顺序覆盖；数学、尾部与未对齐回退不变。
- A 轨预测 394.8 μs；逐例变化 -0.10/0/0/-1.80/-1.60 μs，全套筛选。
- lint ok、violations=[]；preflight checked、rules=[]；未编译或执行 GPU。

## 本轮：L2 预取粒度提示 + 向量数联扫 (2026-11-26)
- 读改为 ld.global.cg.L2::{64,128,256}B；PrefetchBytes @sweep 0,64,128,256（0=父代）。
- GenericVectors @sweep 1,2,4、BigVectors @sweep 2,4，共 24 组合，全套筛选；所有取值整除各形状 tile。
- 数学、旋转、窗口、尾部与未对齐回退不变；PTX 非 sm_90a 专有，无需守卫。
- 预测 A 轨 398.3→396.5 μs，置信度低；lint ok、preflight rules=[]。

## 本轮：收益门槛与现有证据冲突（2026-11-26）
- 待人类确认：要求实现一个改动，同时禁止预期收益不足 2.4 μs 的候选；现有证据无法支持满足门槛的新假设。
- insights H1/H2 均已全套扫描且未保留；旋转及 L2 预取粒度复验也没有稳定全套收益。
- 不重复失败分支，不把未测的新结构收益估成满足门槛；冠军源码保持不变。
- 按歧义退出规则记录；A 轨预测保持 398.3 μs，无新的 GPU 性能或正确性观测。
- 本轮仅执行冠军源码 lint；未编译、运行 GPU、调用平台或提交 git。

## 本轮：窗口大小 × 写回策略联扫 (2026-11-26)
- WindowMiB @sweep 0,32,96,64（0=无属性普通启动）；StoreMode @sweep 1,2,0（__stcs/__stcg/默认）；12 组合，全套筛选。
- 数学、tile、旋转、grid、尾部与未对齐回退不变；无跨调用缓存。
- A 轨预测 398.3→397.3 μs，置信度低；lint ok、preflight rules=[]；未编译或运行 GPU。

## 本轮：vLLM packed 行映射移植 (2026-11-26)
- 来源 vllm@5b5b371e32 activation_kernel 与 cuda_vec_utils，保留 Apache-2.0 SPDX/版权声明。
- 一行一个 CTA，float4/128-bit，block=min(行宽/4,1024)，行内 block 跨步单遍循环，无持久化。
- PackedMaxThreads @sweep 256,512,1024 × PackedCacheMode @sweep 0,1,2,3，共 12 组合。
- 默认 1024、模式 0 保留参考配置；模式依次为 ldg/普通、cs/cs、ldg/cs、cs/普通。
- 固定四元素是题目要求的 float4 数据类型宽度；循环不额外设置可调 unroll 或每线程向量数。
- 普通启动无窗口；未对齐地址、非四整除行宽及超 grid 范围继续原路径，零元素直接返回。
- 全五例与 4×4 样例覆盖；保留原 SELU 常数、近零修正及 7168 总元素数的 exp2 分派。
- 预测 A 轨 398.3→391.8 μs，低置信度；依据 H1/r8 同批信号，行映射独立收益尚无计数器证据。
- 全套筛选，不设 screen_case_index；lint ok、violations=[]；preflight checked、rules=[]。
- 未编译、运行 GPU、调用平台或提交 git；远程验证正确性、寄存器、向量指令与同批计时。

## 本轮 H1：去输出窗口 + __stcs，联扫读提示与 8192² 向量数 (2026-11-26)
- 删除 accessPolicyWindow 与 cudaLaunchKernelEx，统一普通启动；数学、旋转、尾部与未对齐回退不变。
- LoadMode @sweep 1,2,3,0（ldcs/ldg/nc.L1::no_allocate/ldcg）× StoreMode @sweep 0,1 × BigVectors @sweep 2,8,4，共 24 组合，全套筛选。
- BigVectors=8 时 tile=8192 元素，整除 8192²；nc.L1::no_allocate 非 sm_90a 专有，无需守卫。
- 依据 r8 同批 W0/S1 −11.5 μs；按偏差修正预测 A 轨 398.3→391.5 μs。lint ok。
