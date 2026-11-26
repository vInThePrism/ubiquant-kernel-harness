# Softmax

本轮基线取自账号在 2026-11-26 练习赛的 7/7 通过版本，平台总耗时 529.30 µs，929.1759 分。平台记录 https://competition.iquestlab.com/submissions/cmwx2en090sej4u4vkmldnm6e

本地适配器按比赛公布的七个尺寸、归约轴和输入分布取样，以 PyTorch softmax 校验。输入是行优先 FP32，shape 是 GPU 上的 size_t 数组。局部正确性容差采用 rtol=1e-4、atol=1e-6。正式评测以平台为准。

目标用例 `(64, 128, 128, 128), dim=2` 占平台基线 304.83 µs。原版每块覆盖 64 列并分成 8 个归约分组，使用 float4 访问。两个候选都将每线程保留的中间值从 64 个减至 32 个，保留稳定 softmax 及旧版其余分派。

- 32 列、16 个归约分组、float4。远程 H20 目标用例约 468.79 → 477.76 µs，总计 847.28 → 854.33 µs。七组本地校验通过，平台 Run 样例通过，未提交正式评测。
- 32 列、8 个归约分组、float2。远程 H20 目标用例约 468.24 → 475.56 µs，总计 847.32 → 850.74 µs。七组本地校验通过，未发起平台评测。
- 本地 CUDA 12.3 编译报告显示目标入口的寄存器由 102 降到 78，无 spill。两版都回退，保留 64 列基线并停止尝试缩至 32 列的方向。

## 本轮 H0：连续 width=256 直接流式访问
- insights.md 缺失；选择 #4 的 TMA 中转消除假设，不重复缩小 strided tile。
- 保留原条件与 launch，仅将大批量连续 width=256 分派改为现有 float4 ld.cg/st.cs 寄存器 softmax。
- 预测 #4 官方 154.94→144.00 μs，A 轨 243.26→约226.1 μs；总计 529.30→518.36 μs。
- 无计数器，barrier/shared 中转是待验证的开销假设；直接 load 的指令/并发压力是回退风险。
- 七例参数与 def.py 语义已人工核对，仅 #4 命中；稳定最大值归一化及 FP32 数值路径保留。
- lint 零违规，preflight --check-only checked；Mac 未编译、未做 GPU 正确性或计时。
- harness.sol 不支持 softmax，读写带宽下限手算为 #4 约133.55 μs；详细预测及反证见 round_report.md。

## 本轮 H0：#3 融合跨 warp 稳定统计量
- insights.md 仍缺失；保留已验证的 64 列/8 row groups/float4 与 #4 TMA，不重复失败方向。
- 仅对 width=128、inner=128 对齐分派启用：warp 局部 max/exp/sum 同时发布，跨 warp 稳定重标定合并，将 tile 内两次 CTA 同步减至一次。
- 保留跨 tile reuse 同步，所有共享 reader 读完后才能覆盖；没有新异步流水线。
- 预测 #3 官方 304.83→299.00 μs，A 轨 467.55→458.61 μs；总计 529.30→523.47 μs，其余六例预计不变。
- 无计数器，同步瓶颈仅是假设；新增指数和临时寄存器是主要回退风险。#3 手算读写下限267.10 μs，收益空间有限。
- 已逐条人工核对 def.py 七例参数、稳定 softmax 公式及 rtol=2e-3/atol=1e-4；仍待远程验证正确性与性能。
- lint 无违规；preflight --check-only checked、rules=[]。Mac 未编译、未 GPU 测试。harness.sol 仍不支持 softmax。

## 本轮 H0：#4 持久化多级 TMA 环形缓冲
- insights.md 仍缺失；traps 显示 TMA 优于直接 ld，故保留 TMA，补上原版缺失的跨 tile 重叠（原版每 tile 加载→等待→计算→存储串行，同 CTA 内无预取）。
- 仅改 ndim≥4、last-dim、width=256、outer≥32768、outer%8==0、16B 对齐的分派（只命中 #4）：每 CTA 有 kTmaStages 个 8×256 槽，每槽一个 mbarrier，相位按 (local/S)&1 翻转；__syncthreads 后由 thread0 先 fence.proxy.async 再发下一次 TMA。
- grid 改为持久单波：host 端 cudaOccupancyMaxActiveBlocksPerMultiprocessor×SM 数（只缓存设备属性），避免静态分配时迟到的 CTA 拖尾。
- kTmaStages @sweep 2,3,4；S=3 时 smem 24.6KB/CTA，约 8 CTA/SM。
- 预测 #4 官方 154.94→144 μs，总计 529.30→≈518.4 μs；其余六例不变。
- lint 零违规，preflight rules=[]；本机无 nvcc，未编译、未上 GPU。

## 本轮 H0：#2 strided 分派降寄存器 + 细化波次
- insights.md 仍缺失；按 traps 转向 #2 (8,1024,1024) dim=1（达下限 57%）。
- 原分派 16 列×32 行组×float2：64 活值/线程、97 寄存器、约 2 CTA/SM，512 tile / 156 槽 = 3.28 波。
- 新增 kWideVariant（@sweep 0,1,2）：1=16 列×64 行组×float4；2=8 列×64 行组×float2（32 活值，1024 tile）。
- kDim1Blocks（@sweep 512,1024）替换 ndim==3,dim==1 的固定 512 网格；#0 共用此 launch，空 CTA 为回退风险。
- 预测 #2 29.5→~25 μs，总计 529.3→~525 μs。lint 零违规，preflight rules=[]；本机未编译、未上 GPU。

## 本轮 H0（insights H2）：#3 单 CTA 整 slab
- width=128、inner=128 只在 ndim≥4 非末维 launch 中命中（仅 #3）：新增 Slab 分派，Cols=128，32 lane×float4 = 512 B 行段，Warps=RowGroups，grid 16384→8192。
- kSlabRowGroups @sweep 8,16（256/512 线程，64/32 活值）；kSlabStream @sweep 0,1（ldcg/stcs）。未对齐时回退到 Cols=32 Pack=1。
- ndim==3 非末维的 launch 仍为 384×128，#6 不受影响；#0/#2/#4/#1/#5 代码路径不变。
- 预测 #3 304.8→~299，总计 529.3→~523.5 μs。lint 零违规，preflight rules=[]；本机未编译、未上 GPU。

## 本轮 H0（insights H1）：#2 cluster 拆行归约
- ndim==3,dim==1 launch 改为 `__cluster_dims__(8)` 的 dim1_shape（与其他 kernel 共用 shape_body 分派）；只有 width=1024、inner=1024 且 16B 对齐时走新路径（只命中 #2），#0 的分派不变。
- 每个 cluster 的 8 个 CTA 共享一条 Cols 列宽的列带，每个 CTA 负责 128 行；float4 访存，行段 Cols×4 B。CTA 内先归约出每列的 (max, Σexp) 写入 stats；cluster barrier 之后由前 Cols 个线程用 mapa/ld.shared::cluster 读取 8 份统计做稳定合并，scale=exp(Mr−M)/S，仍是单遍读写。
- 同步：B1 用 arrive/wait 发布 stats；__syncthreads 之后 arrive（表示远端读已完成），store 之后 wait（保护 stats/scales 复用与 CTA 退出）。
- kDim1Cols @sweep 64,128（行段 256 B/512 B；每线程 32/64 个活值），kDim1Blocks @sweep 512,1024（按 cluster 做网格步进）。
- 预测 #2 29.5→~26 μs，#0 可能回退 0~0.5 μs，总计 ~526.3 μs。lint 零违规，preflight rules=[]；本机未编译、未上 GPU。

## 本轮 H3：#4 保持网格的 bulk store
- 按 insights H3，仅将 tma_contiguous_tile 的输出改为原地 shared tile，再 bulk store；不改 load、8192 grid、8×256 tile 或其他分派。
- 每行先完整读入寄存器后独占写回；所有 writer proxy fence + CTA 同步后，thread0 bulk copy/commit/wait_group 0。原循环末尾同步保护 tile/barrier 复用。
- 未引入 warp 分工流水线、具名 barrier 或新 tile 常量，无 sweep 参数。
- 预测 #4 官方154.94→150.94 μs，合计529.30→525.30 μs；screen_case_index=4。
- 替代解释：共享写入/同步抵消 store 发射节省；若 #4 不快或 IQR≥3 μs，回滚并重新评估写合并成本。
- 已人工核对 def.py 七例和 rtol=2e-3/atol=1e-4，FP32 数值顺序保留。
- lint violations=[]；preflight --check-only checked、rules=[]；按限制未编译、未上 GPU。

## 本轮：#3 独立 streaming store
- H1/H2/H3 均有 lose 记录；按 traps 的 #3 store 路径建议，新检验 .cs 缓存策略，不重复加宽 tile 或 bulk store。
- 保留 #3 Cols=64、RowGroups=8、Pack=4、16384×128 launch 与普通 load；只对对齐分派的输出使用 __stcs(float4)。
- kSlabStoreStream @sweep 0,1；screen_case_index=3。其余六例及未对齐回退不变。
- 假设降低无复用输出的 L2 保留优先级可省约3 μs；.cs 不保证免除写分配，也可能破坏写合并。无计数器证据。
- 官方预测 #3 304.83→301.83，总计529.30→526.30 μs；逐例预测、反证与语义核对见报告。
- lint violations=[]；preflight --check-only checked、rules=[]；未编译、未运行 GPU 或平台评测。

## 本轮：H1 向 #0 的普通 CTA 向量化迁移
- H1/H2/H3 及 streaming store 已有 lose；仅检验 #0 标量分派，不重复 #2 cluster 或 #3 加宽。
- kSmallStridedCols @sweep 16,32,64，Pack=Cols/16；256 线程、16 row groups、512 grid 不变，行段 64/128/256 B。
- 活值 8/16/32 个，有效 CTA 256/128/64；64 列不足一波为明确回退风险。未对齐保持原路径，其余六例不变。
- screen_case_index=0；预测 #0 官方6.91→5.91 μs，总计529.30→528.30 μs；A 轨预测540.1→539.1 μs。
- 瓶颈机制未有计数器证据；若32/64均不快于16，停止外推行段收益。语义和七例分派人工核对见报告。
- lint violations=[]；preflight --check-only checked、rules=[]；本机未编译或 GPU 测试。

## 本轮：H1 向 #6 的普通 CTA 向量化迁移
- 仅 width=256,inner=2500 的16B对齐分派；kFirstDimCols @sweep 8,16,32，Pack=Cols/8，行段32/64/128 B。
- 保留128线程、16行组和384网格；有效CTA313/157/79，活值16/32/64。未对齐保持原版。
- inner=2500可整除4，末tile最后合法float4为2496–2499；不混列、不越界，稳定FP32算法与共享同步不变。
- 选择H1后续迁移建议：#0的A轨向量化有小幅正向证据；不重复已失败的#2 cluster/#3整slab/#4 bulk store。
- screen_case_index=6；预测#6官方6.98→6.38 μs，总计528.74→528.14 μs，A轨8.48→7.88 μs；其余六例Δ0。
- 无计数器，指令发射/行局部性是假设；固定开销、CTA并发减少与寄存器增长是替代解释，若16/32均不快于8则停止迁移。
- lint ok=true、violations=[]；preflight --check-only checked、rules=[]。未编译或GPU测试；逐例预测和语义核对见报告。

## 本轮：#2 列块错相的循环行遍历
- H1加宽/cluster已失败，改检验insights的替代解释：4KB行跨步可能造成DRAM bank/channel冲突，无计数器证据。
- 只对#2对齐分派启用：row=(row_group+step*32*stride+column_tile*skew)%1024；load/store使用同一映射。
- kWideRowSkew @sweep 0,32,128,256；kWideRowStride @sweep 1,3,5,7，共16组，包含原始顺序。
- 保持16列、32行组、float2、256线程、512网格和64活值；不增加共享内存或同步。
- stride为奇数，32个step构成置换；skew为32倍数，所有行组仍完整覆盖1024行，每列归约集合不变。
- FP32稳定max/exp/sum保留，仅累加顺序变化；其他六例默认映射等价原版，未对齐路径保持原顺序。
- screen_case_index=2；预测A轨31.07→27.57μs，总539.30→535.80μs；官方总526.77→523.27μs。
- 若所有错相组合均不能省3.2μs，则该访问相位假设不足以支持继续优化。
- lint ok=true、violations=[]；preflight checked、rules=[]；本机未编译或GPU测试。

## 本轮：#2 整 line 行段（32 列 float4）
- 仅 width=inner=1024 且 16B 对齐：strided_grid<1024,1024,kWideCols,32,kWideCols/8,Stream>；8B 对齐仍走原 16 列 float2。
- kWideCols @sweep 16,32（16 = 原版），kWideStream @sweep 0,1（ldcg/stcs）；共 4 组。
- 32 列：每线程 128 个活值，每 SM 1 个 CTA，在途 128 KB（与原来每 SM 2 个 CTA 相同），tiles 256。无 cluster、无新增同步。
- 依据：r2 行置换 +19 μs，说明 DRAM 局部性敏感；64 B 只占半条 L2 line。若 32 列不快 ≥1.5 μs，停止调列宽。
- lint violations=[]；preflight rules=[]；本机未编译、未上 GPU。

## 本轮：#2 统计后 L2 重读
- H1/H2/H3 均已有失败记录，采用 wins_traps 的两遍 L2 重读建议。
- 仅 #2 的8B对齐路径：统计后不保留指数数组，重读 float2 并即时 exp/归一化写出。
- 保持16列、32行组、512×256 launch和行映射；不引入异步流水线。
- kWideStatsUnroll 扫8/16/32，kWideWriteUnroll 扫1/2/4/8，共12组。
- 假设减少跨sum同步的活值；额外L2/HBM流量、exp及小展开spill可能抵消收益。
- A轨预测539.3→536.0 μs，#2减少3.3 μs；官方口径526.77→523.47 μs。
- 与#0共用kernel，留空screen_case_index并检查全套间接寄存器影响。
- 保留稳定FP32 max/exp/sum及全部地址覆盖；其他六例数学路径不变。
- lint ok=true, violations=[]；preflight checked, rules=[]；未编译或GPU测试。

## 本轮：#2 整行连续两阶段（协作启动 + 网格屏障）
- 仅改 16B 对齐的 width=inner=1024 分派：每个 CTA 读 R 行 × 1024 列，每行 4KB 连续（256 线程 × float4），求每列的部分 (max,sum) 写入 scratch。
- 网格屏障（计数器单调递增；cudaLaunchCooperativeKernel 保证所有 CTA 同时驻留）后，合并同一 outer 的部分统计，从 L2 重读本 chunk 并归一化写出。
- 与 r4 的同 CTA strided 重读不同：这里检验的是"整行连续访问改善 DRAM 行局部性"。
- ndim3/dim1 的 launch 改为 grid=SM 数×占用率（协作启动）；#0 只用 64 个 tile。scratch 只存本次调用的统计，容量不够时回退原路径。
- @sweep：kTwoPassRows 32,64,128；kTwoPassBlock 8,16；kTwoPassStream 0,1，共 12 组。
- 风险：屏障约 1 μs、额外的 L2 重读，以及输出把输入挤出 L2。lint 和 preflight 都干净，本机未编译。

## 本轮：PyTorch persistent warp 前向 FP32 移植
- 按强制移植轮覆盖 H1 排序：提取 PersistentSoftmax.cuh 的非 masked、非 log 前向，完整保留 BSD-3-Clause 许可。
- 新分派覆盖连续 width=10/256/512；默认 subgroup=min(nextpow2,32)，短行每 subgroup 2 行，其余1行，128线程。
- 保留 scalar load、寄存器指数数组、独立 max/sum shuffle、除法输出，无 shared 或 barrier；跨步路径不变。
- shape 仅在设备端，host 预发射覆盖上界：默认 #1/#4 恰好等于参考 CTA 数；小用例多余 CTA 掩码退出，不做持久化。
- rows 超过 launch 覆盖范围时全体 CTA 回退原 grid-stride；非128线程不得进入原固定128线程 TMA helper。
- sweep 标记线程数、subgroup上限、短行batch/cutoff及三种launch覆盖量；超过24组合由驱动逐参数扫描。
- 默认七例：#0/#2/#3/#6原路径，#1/#4/#5新路径；支持任意更多行的安全回退，未缓存输入输出。
- 预测 A轨539.3→535.5μs：#4 -4.0、#1 +0.4、#5 -0.2；无计数器，收益不确定。
- 已失败的直接float4路径不等价本次一warp一行的标量参考；仍是明确的负向先验。
- lint ok=true、violations=[]；preflight checked、rules=[]。未编译、未运行GPU或平台。
