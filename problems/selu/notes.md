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

## 本轮：H2 同步规范缺失（2026-11-26）
- 待人类确认：工作副本不存在 docs/SCHEDULE_V2.md；H2 要求 schedule v2 生成同步协议，禁止手写 mbarrier/phase。
- H1 已由 r10 落地，H3 预期 ≤1 μs，不满足本轮 ≥2.3 μs 门槛；不重复缓存提示扫描。
- 未生成候选，保留冠军源码；请驱动补齐 schedule v2 规范与生成接口后重试 H2。
- 预测维持同批 A 轨基线 387.2 μs，无新的性能或正确性观测。

## 本轮：H2 同步持久 CTA 子假设（2026-11-26）
- 仅 #4 改为有限 CTA 的 grid-stride tile 循环，自然顺序替代原旋转映射；其余分派不变。
- PersistentBlocksPerSM @sweep 2,4,8,16 × BigVectors @sweep 2,4,8，共12组合，默认8×4。
- 78为H20硬件SM数；CTA驻留分布不作保证，不使用共享内存、异步拷贝或手写同步。
- 保留float4读写、SELU数学、未对齐与尾部标量处理；无输入输出缓存。
- 父代#4有16384个CTA，假设调度摊销可省2.5 μs；无动态计数器，低置信度。
- A轨预测387.2→384.7 μs，screen_case_index=4；其他四例预测不变。
- lint ok、violations=[]；preflight checked、rules=[]；编译、正确性和性能待驱动H20验证。

## 本轮：候选收益门槛与 H2 前置条件（2026-11-26）
- 待人类确认：请补齐 notes 已记录缺失的 schedule v2 规范与同步生成接口，或提供新的结构性假设证据。
- H1 已落地；H3 预期 ≤1 μs，不满足本轮 ≥2.3 μs 要求。
- H2 的同步持久 CTA 子假设在 r14 最大例慢 13.14 μs；不据此否定 TMA bulk 写回，但也不重复该映射。
- 本轮不为未验证结构虚报收益；保留冠军源码，未生成可送测候选。
- predicted_total_us=387.2，沿用同批 A 轨基线；没有新的性能或正确性观测。
- lint ok、violations=[]；未编译、运行 GPU、调用平台或提交 git。

## 本轮：H1 全套分组数据流（2026-11-26）
- 将全量float4预载改为组内加载、计算、写回；保持缓存策略、旋转及数学路径。
- GroupVectors @sweep 1,2,4,8 × GenericVectors @sweep 2,4,8，共12组合；#4保留BigVectors=4。
- Group=min(GroupVectors,Vectors)，所有取值整除Vectors；Group覆盖Vectors包含父代数据流对照。
- 扩展H1至全部向量分派，检验累计收益；不设screen_case_index。
- 低置信度预测387.2→384.8 μs；#0–#4分别-0.2/-0.3/-0.4/-0.5/-1.0 μs。
- 保留任意输入数学、非对齐及标量尾部；无跨调用缓存，无新增同步。
- lint ok、violations=[]；preflight checked、rules=[]；编译、正确性与计时待H20驱动。

## 本轮：H3 前置条件复核（2026-11-26）
- 待人类确认：docs/SCHEDULE_V2.md 仍不存在，无法按强制规范生成 H3 的异步同步协议。
- H1 已由 r16 全套扫描后判 lose；不重复分组数据流或其参数扩展。
- H2 预期仅省 0–1 μs，低于本轮要求的 ≥2.3 μs；无证据支持提高预测。
- 不生成未经协议验证的 H3 候选，冠军源码保持不变，无新增扫描常量。
- 预测沿用同批 A 轨基线 387.2 μs，不宣称性能提升；编译、正确性及计时未运行。

## 本轮：H1 全预载、全计算、集中写回（2026-11-26）
- 保留全量float4预载，将所有激活计算置于集中写回之前，不重复r16分组加载。
- 带寄存器读写约束的空asm编译器栅栏固定阶段边界，无线程同步或共享内存。
- Threads @sweep 128,256,512；GenericVectors @sweep 2,4,8；BatchStores @sweep false,true，共18组合。
- false为原逐向量计算写回对照；BigVectors、缓存提示、旋转大小、数学与标量回退保持原值。
- 机制是假设：集中写请求减少算术与写回交错；代价可能是输出寄存器活跃期增加。
- 低置信度预测387.2→384.8 μs；不是由带宽下限或静态指令数推得的保证。
- 全五例筛选；若最优BatchStores=false或同参数true收益不足1.16 μs，停止该结构。
- lint通过，无违规；初稿preflight rules=[]，最终编译、正确性和计时由H20驱动验证。

## 本轮：H2 仅#1缓存提示消融（2026-11-26）
- 固定#1的256线程、2向量、16 MiB旋转与普通启动，模板化读写提示，其余分派保持原实例。
- TargetLoadMode @sweep 0,1,2,3 × TargetStoreMode @sweep 0,1,2,3，共16组合，包含冠军0/1。
- 写模式为默认/stcs/stcg/stwb；默认与wb可能等价，用作对照；无窗口或新同步。
- 按固定读提示比较写提示，避免把读策略收益误归因于写策略；无计数器，机制仅是假设。
- 选择insights H2；不重复r16分组和r18集中写回，数学及非对齐/尾部路径保持原值。
- screen_case_index=1；低置信度预测A轨387.2→386.9 μs，仅#1省0.3 μs，低于全套提交门槛也照常交候选。
- lint通过，violations=[]；preflight --check-only通过，rules=[]；H20驱动负责最终编译、正确性和计时。

## 本轮：换写法轮 #1（2026-11-26）
- kVariant @sweep 0,1,2 只作用于 6144x4096 分派；其余分派保持冠军实例。
- 0=当前 CTA 跨步 tile；1=FlashInfer split 循环（SplitUnroll 2,4,8 × SplitIters 1,2,4）；2=变体0+ex2.approx.ftz+__stwb。
- ex2 路径对 x 钳到 ≥-126，NaN 经 scale*x 传播；接近零的多项式分支不变，容差余量与原解相同。
- 标量尾部抽成 run_scalar；保留非对齐与尾部兜底路径。
- 待人类确认：现有分派按精确元素数（count==…），有被判为打表的风险；本轮没有改动，以免影响其他用例的计时。
- lint ok、preflight rules=[]；预测 386.8 μs（#1 -0.4）。

## 本轮：#1 地址所有权换写法（2026-11-26）
- 0复用库r409000_v2的CTA跨步tile、FlashInfer ex2、stwb；删去旧split落选结构。
- 1新设计跨平面映射；2借vLLM packed循环将连续片段交给warp；三者全部预载，不重复分组/持久结构。
- kVariant 0,1,2 × TargetThreads 128,256,512 × TargetVectors 1,2,4，共27组合，交驱动扫描。
- 精确count分派替换为连续行宽档位、二次幂和长宽关系；已知其他四例保持原模板实例。
- 向量bulk映射为双射；非对齐、尾部与零尺寸保持通用处理，无缓存输入输出。
- H2延伸，按换写法要求固定数学/缓存以比较地址布局；无计数器，不宣称瓶颈已确定。
- screen_case_index=1；预测A轨387.2→386.5 μs，仅#1 -0.7 μs，低于全套门槛仍交候选。
- lint ok、violations=[]；preflight --check-only checked、rules=[]；编译、正确性和性能待H20驱动。

## 本轮：#1 换写法——TMA bulk 单级（2026-11-26）
- 0=库r409000_v2（CTA tile+ex2+stwb）；1=新设计 cp.async.bulk 整块读→smem 原地 SELU→bulk 写回；2=变体0+ld.global.cg.L2::256B 读。
- kVariant 0,1,2 × TargetVectors 1,2,4 × BulkBytes 8192,16384,32768（静态 smem ≤32 KiB）。
- bulk 单级、无 warp 分工；mbarrier 只用一次（phase 0），store 后 wait_group.read 0 再退出。
- #1 分派从精确 count 改为长宽比特征（lo%1024==0，1<hi/lo≤1.5）；其他分派仍按 count，未动。
- 非对齐和尾部仍走 selu_scalar 兜底；lint/preflight 通过，rules=[]；screen_case_index=1，预测 386.7 μs。

## 本轮：H2 显式 L2 evict_first 策略（2026-11-26）
- kPolicy 0/1/2/3=冠军/只读/只写/读写；createpolicy fractional fraction=1，所有访问行均为evict_first。
- 读保留cg，写保留cs，仅增加显式L2 cache_hint；不使用evict_last或跨调用驻留窗口。
- GenericVectors扫1/2/4/8，与kPolicy共16组合；#1保持2向量、#4保持4向量，其余分派使用GenericVectors。
- kPolicy=0且GenericVectors=2保留冠军映射、数学、读写指令；按相同Vectors比较策略收益。
- 全套筛选，无screen_case_index；没有计数器，L2压力及写分配改善仅为假设。
- 预测A轨387.2→386.4 μs；#0/#1/#2/#3/#4分别-0.15/-0.10/-0.25/-0.30/0 μs。
- SELU常数及近零分支不变；非对齐、标量尾部、零尺寸均保留，无新增同步或缓存。
- lint ok、violations=[]；preflight checked、rules=[]；本机无编译或GPU正确性结论。

## 本轮：#0 换写法（2026-11-26）
- 新增 count<=2^24 小问题分派（按规模特征，不按精确形状），只覆盖 #0；其余分派和实例与冠军相同。
- 0=库 r409000_v2（CTA tile + ex2 + stwb）；1=每 CTA 处理 K 个连续 tile，先发全部读（H3 的静态版本）；2=变体 0 + 旋转窗口扫描。
- kVariant 0,1,2 × TargetVectors 1,2,4 × TargetK 2,4,8 × TargetRotation 0,16,48,32。
- 多 tile 时尾部 CTA 用 ntiles 做越界保护；非对齐和标量尾部仍走 selu_scalar 兜底。
- lint ok，preflight rules=[]；screen_case_index=0，预测 386.9 μs（#0 -0.3 μs）。

## 本轮：#0 静态整波条带换写法（2026-11-26）
- 0直接复用r390000_v0的K=1库路径；1新设计整波CTA跨grid条带；2条带+冠军数学/stcs。
- 变体1/2按78物理SM取整CTA数，K静态展开，每条带仅V个float4活跃，不重复r26的K*V全预载。
- kVariant 0/1/2 × TargetVectors 1/2/4 × TargetK 2/4/8，共27组合交驱动扫描。
- 分派用n,m均<=4096的小矩阵特征；其余四例原判断及实例不变，任意对齐和尾部仍有兜底。
- H3低置信度延伸；静态整波不保证最后条带满波，无计数器，不宣称调度瓶颈已证实。
- screen_case_index=0；预测全套387.1 μs，#0省0.1 μs；失败则停止此方向。
- lint ok、violations=[]；preflight checked、rules=[]；GPU编译/正确性/性能由H20确认。

## 本轮：#0 换写法（以冠军 stcs 路径为基准，2026-11-26）
- 写法库里 #0 的变体都基于 exp2+stwb（41.5 μs），比冠军（38.7 μs）慢，所以变体 0 改用冠军自己的 __expf+__stcs 路径。
- 新增 count<=2^24 分派（按规模特征）；#3 元素数 >2^24，仍走原来的 else，其他分派不变。
- 0=冠军路径，扫 SmallVectors 1/2/4 × SmallRotation 16/32/48；1=整 grid 倒序；2=exp2 数学+stcs（区分 stwb 和 exp2 各自的损失）。
- 非对齐/尾部仍走 selu_scalar；lint 通过；screen_case_index=0，预测 387.0 μs（#0 -0.2）。

## 本轮：#0 OneFlow 打包循环换写法（2026-11-26）
- 读取OneFlow elementwise.cuh指定134–155行，移植ApplyGeneric线性pack索引和grid-stride循环，文件头保留Apache许可声明。
- 新分派用n、m均<=4096；0=冠军run_tiled<2,32,false>原样；1=OneFlow float4循环；2=1+现有FlashInfer exp2数学。
- TargetThreads 128/256/512 × TargetPacks 1/2/4；冠军配置固定，不靠猜选参数。
- 无固定驻留grid、共享内存或同步；保留非对齐、尾部、零尺寸兜底，不缓存输入输出。
- 换写法要求优先于insights排序；H3已失败，不重复静态整波条带，预计总计386.9 μs（#0 -0.1）。
- screen_case_index=0；lint ok、violations=[]；preflight checked、rules=[]；GPU验证待驱动。

## 本轮：逐分派线程数/数学路径参数化（2026-11-26）
- Threads 改为模板参数；GenThreads 128/256/512 × GenExp2 × MidExp2(#1) × BigThreads 256/512，共 24 组合。
- 默认值与冠军逐字节等价；#2 保持 <256,2,32,true> 原样；加 __launch_bounds__(Threads)。
- lint ok；无 screen_case_index（涉及多分派）；预测 386.4 μs。

## 本轮：H1 目标 CTA 粒度扫描（2026-11-26）
- #1 MidThreads 128/256/512 × MidVectors 1/2/4；#2 OddThreads 128/256/512 × OddVectors 1/2/4。
- 合计81组合，驱动按规则逐参数扫后合并；各分派256线程/2向量为冠军对照。
- #0/#3/#4 分派和模板实例不变；#2本来已是H1要求恢复的原路径，无误路由可修。
- 只验证H1，不重复notes已有的H2显式L2策略尝试；预计A轨总384.82 μs，#1 -0.45、#2 -0.05。
- 常数、近零分支、非对齐/尾部/零尺寸处理保持；不依赖输入分布或缓存输入结果。
- lint ok、violations=[]；preflight checked、rules=[]；无screen_case_index，编译/正确性/性能待H20驱动。

## 本轮：孵化 1/3，#0 OneFlow 循环挑战者调优（2026-11-26）
- 诊断：16384 CTA×256 线程、每线程每迭代 1 个 float4，在途读少；顺序遍历，无冠军的尾部优先顺序。
- 改为每迭代先发 TargetUnroll 个 CTA 合并 float4 读再计算写回；TargetReverse 倒序遍历 chunk。
- 扫 TargetThreads 128/256/512 × TargetUnroll 1/2/4/8 × TargetReverse 0/1（24 组合）；kVariant=2 固定。
- 余量 pack 用普通 grid-stride，标量尾部仍走 run_tiled 兜底；其他分派不变。lint ok。

## 本轮：孵化2/3，#0 OneFlow适度CTA复用
- 仅缩小OneFlow启动grid，每CTA平均处理TargetGridChunks个chunk，保留打包循环、数学和读写策略。
- Threads 64/128/256 × Unroll 1/2 × GridChunks 1/2/4/8，共24组合；128/2/1为前代对照。
- grid充足且无smem/同步；调度成本可摊薄仅是假设，历史持久循环失败使置信度低。
- 默认128/2/2仍有8192 CTA；其他四分派不变，保留全部尾部及非对齐兜底。
- 预测相对挑战者前代#0 -0.15 μs、总386.95 μs；screen_case_index留空。
- lint ok、violations=[]；preflight checked、rules=[]；GPU验证待驱动。

## 本轮：孵化3/3，#0 OneFlow 挑战者加冠军式旋转顺序
- 诊断：GridChunks=1 时每 CTA 只做 1 个 chunk，和冠军的差别只剩顺序（整体倒序 vs 32 MiB 尾部旋转）、线程数、数学路径。
- TargetReverse 换成 TargetRotationMiB：0=整体倒序（前代最优），16/32/48=先做末尾 R MiB，其余按顺序。
- 扫 RotationMiB 0/16/32/48 × Threads 64/128/256 × kVariant 1/2，共 24 组合；Unroll=2、GridChunks=1 固定。
- 其他四个分派不变；lint ok。若最优仍比冠军慢 >0.3 μs，就放弃 OneFlow 写法。
