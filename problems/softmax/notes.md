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

## 本轮：H2 并行 shape 加载
- 当前 #4 已走 warp 路径，H1 的 TMA 前提已变，本轮选 H2 公共固定开销假设。
- ndim=2/3/4 按 host 元数据模板化，子组各 lane 独立加载一个 extent，再 shuffle 广播并展开乘积；其他 ndim 原逻辑回退。
- kShapeLoadMode @sweep 0,1,2（普通/只读/volatile），kShapeGroup @sweep 4,8,16,32，共12组。
- shape 仅读取合法轴；全部线程参与 shuffle；无数组动态索引、无共享内存、无新增 barrier。
- 七例 width/outer/inner 与原版相同，FP32稳定softmax、地址映射、launch覆盖和任意大shape回退不变。
- 全套筛选，不填 screen_case_index；预测A轨535.53→532.23μs，各例节省0.2–0.6μs，总3.3μs。
- 此预测在H2原估计上沿，置信度低；若#5不省0.2μs或总改善不足1.61μs，停止此方向。
- lint ok=true、violations=[]；preflight checked、rules=[]；未编译或GPU测试。

- 本轮H1：#4有262144行，warp容量仅131072，实际回退到64线程/每CTA四行float4路径。
- 改为非持久化单buffer TMA，扫描Rows 8/16/32、Threads 64/128/256、Grid 8192/32768/65536。
- 默认每tile16行、128线程；每CTA一块有效tile，无预取或warp分工。
- 沿用原TMA等待协议，所有读者完成后CTA同步，才允许下一tile覆盖共享内存。
- 稳定FP32统计及输出映射保留；未对齐、非整tile形状回退；其余六例launch不变。
- screen_case_index=4；预测A轨535.53→531.93μs（#4 -3.6μs），置信度低，需远程验证。
- lint无violations，preflight checked且rules=[]；本机无编译/GPU结果。

## 本轮：H3 小跨步加载与 max 解耦
- 仅 #0/#6 的16B对齐路径：先加载完整寄存器tile，再以独立max链归约；指数、sum和写回保持原算法。
- Pack扫描1/2/4，max链数扫描2/4/8/16，共12组；列宽分别为16×Pack、8×Pack，线程映射及16行组不变。
- 所有循环完全展开，partial索引为编译期常量；空链为负无穷，尾列pack不越界。
- H3原估计不足本轮门槛；结合缩短max链和改变并发tile数，预测#0 -1.7、#6 -1.5μs，置信度低。
- A轨预测535.53→532.33μs；目标两例均接近各自实测拷贝下限，是乐观且可被逐例时间推翻的预测。
- #0/#2共用kernel，可能间接受寄存器分配影响；不填screen_case_index，检查全套。
- 稳定FP32 softmax、全部地址覆盖和未对齐回退保留；无新增同步、缓存或异步流水线。
- lint ok=true、violations=[]；preflight checked、rules=[]；未编译或GPU测试。

## 本轮：H1 #3 online短组统计后重读
- 原#3实际命中strided_grid<128,128,64,8,4>，每线程16×4个值跨归约同步存活。
- 仅替换128×128跨步对齐分派：短组FP32 online max/sum，shared合并统计后重读float4即时归一化。
- kOnlineCols扫32/64/128，kOnlineGroupRows扫2/4/8/16，共12组；组长裁剪到线程持有步数。
- 保留原128线程、16384 CTA和任意outer覆盖，非对齐及其他几何走原回退。
- shared统计写后CTA同步；下一tile覆盖前CTA同步；没有异步流水线或跨调用数据缓存。
- 风险为新增读取、指数与shared归约成本；高驻留仅是假设，未用静态聚合计数证明。
- 预计同次A轨535.53→533.53μs，#3 -2.0μs；不直接与平台历史523.39μs比较。
- #6与其共用kernel实例，资源变化可能间接影响，故全套筛选，不填screen_case_index。
- 稳定FP32 max/exp/sum保留；各列与归约行精确覆盖，不依赖输入分布或种子。
- lint ok=true、violations=[]；preflight checked、rules=[]；未编译或GPU测试。

## 本轮：换写法轮 #3（slice_shape 三变体）
- ndim>=4 非末轴改为独立 kernel slice_shape<kSliceThreads>，#6 仍用 device_shape<128,false> 384×128。
- 变体 0=原 64 列×8 行组；1=kV1Cols(64/128)×kV1RowGroups(8/16/32) 整片映射，kV1Blocks 4096/8192/16384；2=变体1+ldcg/stcs。
- 非 16B 对齐或其他几何的 ndim>=4 输入走 general_row 兜底（原未对齐 128×128 专用路径不再使用，正确但慢）。
- launch_bounds(Threads) 保证 1024 线程配置可启动。lint/preflight 干净，未编译。

## 本轮：#3 列所有权三变体
- 0 保留冠军 strided_grid<128,128,64,8,4>；1 每线程保存完整128元素列；2 每warp独立负责8个归约行组。
- 已列仓库均移植过，按换写法轮规则设计新结构；读 PyTorch SoftMax.cu 290–347，借鉴 x==1 列所有权。
- 变体1结合 persistent 寄存器保存避免三遍读取；变体2结合当前打包访存和 PyTorch warp 内归约。
- 仅 ndim>=4 非末轴、width=inner=128 且16B对齐进入三变体；其他几何保持通用兜底。
- kVariant=0/1/2，kSliceBlocks=8192/16384/32768，kWarpPack=1/2/4；27组合，驱动可逐参数扫描。
- 无新增异步流水线；变体2各warp独立，没有跨warp共享统计或barrier，循环无需CTA同步。
- H1在线重读已被r13否定，本轮改测消除跨warp同步；寄存器压力/变窄访存是风险。
- screen_case_index=3；预测同次A轨535.53→534.53μs，仅#3 -1.0μs，其他六例预测不变。
- lint ok=true、violations=[]；preflight checked、rules=[]；本机未编译或GPU测试。

## 本轮：换写法轮 #3（整片 TMA 流水）
- kVariant 0=原strided_grid；1=persistent每SM一CTA，128×128切片64KiB bulk TMA入Stages级ring，shared列归约后float4写；2=1+__stcs。
- 扫 kSliceThreads 256/512/1024、kSliceStages 2/3、kSliceChunks 1/4/16；动态smem≤224KiB，首次调用设置属性。
- 协议：thread0 expect_tx+发TMA；全员try_wait parity；尾部__syncthreads后才覆盖buffer。
- 非匹配ndim>=4形状在新kernel里走general_row兜底。lint/preflight干净，未编译。

## 本轮：H2 完整warp多行寄存器批处理
- #4原回退已经是float4+16-lane归约，本轮不重复宣称向量化或移除TMA收益。
- 新映射每完整warp批处理Batch行，各lane两组float4；交错独立行加载/max/exp/sum，指数保留到归一化。
- kBatchedThreads扫64/128/256，kBatchedRows扫1/2/3/4，共12组；grid由原覆盖容量和每CTA行数推导。
- 仅last且ndim>=4、width=256、16B对齐进入新路径；其余六例原实例和launch不变。
- FP32稳定softmax，单次输入读与输出写；完整warp参与shuffle，尾行仅屏蔽访存，无shared或异步同步。
- 风险：Batch增大寄存器压力，完整warp行归约多一次shuffle；独立链和调度收益仅是假设。
- screen_case_index=4；预测同次A轨535.53→534.73μs（#4 -0.8μs），低于全套保留门槛仍交候选。
- lint ok=true、violations=[]；preflight --check-only checked、rules=[]；本机未编译或GPU测试。

## 本轮：换写法轮 #2（cluster 拆归约轴）
- device_shape 主体抽成 shape_body；新增 cluster_shape<ClusterN,Cols,Stream>（__cluster_dims__，256 线程）。
- 变体0=原512×256 strided_grid<1024,1024,16,32,2>；1=QuACK cluster_n拆行，DSMEM交换列max/sum；2=1+ldcg/stcs。
- 扫 kClusterN 2/4/8、kClusterCols 16/32/64（Pack 2/4/4）、kClusterCtas 1024/2048/4096。
- 条件 width==1024 且 inner%Cols==0 且对齐；否则走 shape_body<256,false> 兜底（#0 在变体1/2下也走这里，grid变大）。
- 同步：__syncthreads合并warp partial→cluster.sync→读远程max→…→cluster.sync→读远程sum；末尾cluster.sync。
- screen_case_index=2；预测#2 -2.0、#0 +0.3。lint/preflight干净，未编译。

## 本轮：换写法轮 #2 shared驻留与成对统计
- 0=当前冠军16列32行组float2；1=shared保存输入及指数；2=shared保存输入+QuACK warp max/sum成对合并后重算输出指数。
- 已列仓库均移植过，按规则变体1设计新结构；仅阅读QuACK reduce.py 271–370，借鉴统计对合并算法，无逐行复制。
- kResidentCols扫2/4/8，kResidentPack扫1/2/4（Pack裁剪到列宽），含变体共27组合。
- 线程数仍256，行组=256/(Cols/Pack)，精确覆盖1024行；shared数据最大32KiB，统计另占512B。
- 变体1两次统计CTA屏障；变体2一次统计CTA屏障；每tile末尾屏障防止覆盖尚未读完的shared。
- 仅原width=inner=1024且16B对齐路径改变，8B对齐和非对齐保留旧路径；任意形状兜底保留。
- #0共用kernel，可能受资源分配间接影响；不宣称已降低实际寄存器数或提高驻留，需看远程编译产物。
- screen_case_index=2；预测同次A轨535.53→534.53μs，#2 -1.0μs，其余预测不变。
- lint ok=true、violations=[]；preflight --check-only checked、rules=[]；本机未编译或GPU测试。

## 本轮：换写法轮 #2 OneFlow独立warp列组
- 0=冠军原strided_grid与launch；1=OneFlow SoftmaxWarpImpl寄存器缓存+warp归约的strided适配；2=1+PyTorch persistent双行批处理。
- 只读OneFlow softmax.cuh 223–309；解文件头保留Apache-2.0许可说明与来源。
- kVariant扫0/1/2，kColumnPack扫1/2/4，kColumnBlocks扫256/512/1024，共27组合，按驱动规则可逐参扫。
- 每warp持有Pack个独立列，lane分担1024归约元素，保存指数单遍读写；没有shared统计、CTA屏障或异步拷贝。
- 仅原width=inner=1024路径启用；非对齐保留旧路径，所有其他几何保留原有兜底。
- #0共用kernel实例，grid与资源变化可能影响；其余五个用例原实例与launch不变。
- 风险：跨步sector利用率下降，Batch×Pack增大寄存器活值或产生spill；不能仅凭取消屏障推断加速。
- screen_case_index=2；预测同次A轨534.8→533.8μs，#2 -1.0μs，其他用例预测不变。
- lint ok=true、violations=[]；preflight --check-only checked、rules=[]；未在本机编译或GPU验证。

## 本轮：#2 常驻 grid + 跨 tile L2 预取
- 假设：#2 每 SM 2 CTA 锁步，exp/屏障阶段无读请求导致 HBM 空泡；尾波仅 44 CTA。
- strided_grid 加 Prefetch 模板参数：处理当前 tile 前对下一 tile(tile+gridDim) 每行 2 个 32B sector 发 prefetch.global.L2（每线程 8 条）。
- 仅 width=inner=1024 且 8B 对齐路径启用；ndim3/dim1 launch grid 改为 kWideBlocks（#0 只有 64 tile，不受影响）。
- 扫 kStridedPrefetch 0/1/2（无/L2/L2::evict_last）x kWideBlocks 128/156/256/512，共 12 组。
- screen_case_index=2；预测 #2 -2.5 μs，总 532.3。lint/preflight 干净，未编译。

## 本轮：OneFlow 孵化 1/3，warp 内列组布局
- 保留独立warp统计、寄存器缓存指数与单遍输入；相邻lane分配相邻列pack，其余lane位分担归约轴。
- kColumnLanes=2/4/8 × kColumnPack=1/2 × kColumnBlocks=78/156/312/512，共24组合。
- launch保持原1024×256；仅oneflow_columns内部屏蔽超出活动grid的CTA，其余路径launch不改。
- 每warp覆盖ColumnLanes×Pack列，shuffle offset仅取≥ColumnLanes，不混合独立列。
- Width=Inner=1024且对齐才命中；列组整除Inner，归约步数精确覆盖1024，输出无重叠。
- 无shared统计、CTA屏障或异步拷贝；每线程活值随列组增加，spill/驻留下降是主要风险。
- 偏离insights H1/H2：本轮指定孵化#2的OneFlow路径，不能改#3/#4结构。
- screen_case_index留空；相对挑战者#2 98.62预测83.62μs，总587.5μs（按同次冠军534.8估算）。
- lint/preflight静态检查通过；本机未编译、未进行GPU正确性或计时。

## 本轮：OneFlow 孵化 2/3，online 统计 + 部分寄存器缓存
- 诊断：lanes=8 时每线程缓存 256 值 → 255 寄存器、spill、1 CTA/SM。
- 新 oneflow_online<Lanes,Chunk,Cached>：分块 online max/sum，warp 内成对合并 (m,s)；Pack 固定 1。
- 前 Cached 步留寄存器，其余第二遍从 L2 重读后 __expf(x-m)*inv 写出。
- warp 交错映射 group=warp*kColumnBlocks+blockIdx，活动 CTA 间列组均衡；多余 CTA 直接返回。
- 扫 Lanes 4/8 × Blocks 156/312 × Chunk 16/32 × Cached 0/32/64 = 24 组。
- 预测 #2 43.5→~33 μs；lint/preflight 干净，未编译。

## 本轮：NVIDIA online-softmax 强制移植
- 读取指定 benchmark/README/LICENCE，文件头保留完整 NVIDIA BSD-3-Clause。
- 移植 MD/reduce_md_op 与 online_softmax 两遍扫描，保持一 CTA 一行、标量访存和默认256线程。
- CUB 替换为 warp shuffle + shared partial + CTA 屏障；不引入异步流水线。
- 独立 Online 模板实例，跨步路径与小分类行分派保持原实例。
- 扫 Scope 0/1/2、Threads 32/64/256、CoverageMultiplier 1/2/4，共27组；默认仅 #1。
- 设备 shape 适配：固定 grid 覆盖，超额 CTA 返回，覆盖不足使用原路径，无行持久化循环。
- 当前默认预测 #1 +6.5μs，总541.3μs；相较冠军增加读流量，低活值收益尚无实测。
- screen_case_index 留空，按移植轮要求全套比较。
- lint ok=true/violations=[]；preflight checked/rules=[]；本机未编译及GPU验证。
