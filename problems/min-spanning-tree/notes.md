# Minimum Spanning Tree 规格核对

## 函数签名

```cpp
extern "C" void solution(const float* A, float* min_weight, size_t n);
```

与平台 starter.cu 和同源 def.py 的参数声明一致。两个指针均指向设备内存；函数无返回值，结果写入 min_weight[0]。

## 数据类型与内存布局

- A 为连续行主序 n×n 的 FP32 邻接矩阵，元素 A[i*n+j] 表示顶点 i 到 j 的边权。starter 没有 stride 参数；同源生成器分配连续二维矩阵。
- 输入是无向图，矩阵对称；正整数值表示存在边，0 表示没有边。测试生成器的对角线为 0。
- min_weight 为一个 FP32 标量；n 为 size_t 顶点数。

## 精确数学定义

令 V={0,…,n−1}，E 为所有满足 i<j 且 A[i*n+j]>0 的无向边。连通时输出

\[
\min_{T\subseteq E:\ (V,T)\text{ 连通且无环}}\sum_{(i,j)\in T}A[i n+j].
\]

每棵候选树包含 n−1 条边，输出仅为总权重，不要求输出边集合。题面规定不连通时输出 −1。同源参考采用 Prim：从顶点 0 开始，每次选取连接树内外的最小边并更新其余顶点的最小连接代价；其不连通返回值为正无穷，与题面不一致。本轮用户明确指定 def.py 为语义权威，因此实现不连通返回 +inf。参考对 n≤1 输出 0，题面未另行说明该边界。

def.py 声明 is_exact=True，但实际 verify_result 使用 rtol=1e−4、atol=1e−3 的近似比较；因此不能仅根据 is_exact 字段推断为逐位比较。

## 所有测试 shape

| 用例 | A shape | 输出 |
| --- | --- | --- |
| n=1024 | (1024,1024) | 一个 FP32 标量 |
| n=2048 | (2048,2048) | 一个 FP32 标量 |
| n=4096 | (4096,4096) | 一个 FP32 标量 |
| n=6144 | (6144,6144) | 一个 FP32 标量 |

另有 n=4 的展示样例，其 MST 总权重为 10，不属于上述四个计时用例。同源生成器先构造随机树保证连通，树边权在 1…10；随后最多添加 2n 条不同的无向边，新增边权在 1…20。实现不能依赖这些随机生成细节或固定种子；题面未给一般输入边权的上界。

## 分值与标程耗时

- 平台页面：practice-2026-11-25，Problem C，H20。
- 基础分 1000，最高分 1500；problem.toml 原 base=1000.0，已经一致。
- 标程总 GPU 时间 T_std=66.7267 ms；已记录到 problem.toml 的 t_std_ms。
- 分数为 base×min(1.5,T_std/总 GPU 时间)，四舍五入至四位小数。

## 题面与本轮实现约束

平台题面没有限定必须使用某一种 MST 算法。必须正确处理缺边、对称邻接矩阵及不连通情况；边界和非整除尺寸不能依赖四个公开 shape。

本轮要求 CUDA C++、完全一致的入口签名、自包含且只使用 CUDA/标准库头文件；不得包含 CUTLASS/CuTe/Thrust，不添加 @schedule。必须以指定 seed 移植，保留其适用的核心结构，复制代码须保留原版权和许可。禁止缓存输入或结果、依赖种子或绕过算子语义。不提交 git、不调用平台。

## 参考来源

### 语义核对（只读）

- 仓库：tensara/problems。
- commit：5adad3f4874dadf554aa20a7eed5c3aa52e1e08a。
- 许可证：NONE；仅阅读，未复制代码。
- 文件：vendor/refs/tensara__problems/problems/min-spanning-tree/def.py 与 problem.md。
- 用途：核对参数、测试尺寸、生成器、Prim 语义及验证容差；不连通结果与本地平台题面存在上述冲突。

### 算法移植 seed

- 仓库：rapidsai/raft，role=seed。
- commit：b74966fbea46a48021b2fdcc36889f9a123aeaeb。
- 许可证：Apache-2.0；原版权为 NVIDIA CORPORATION & AFFILIATES，2020–2026。解文件头保留原 SPDX 声明并附 Apache 许可说明。
- 已读文件（相对于 vendor/refs/rapidsai__raft/）：cpp/include/raft/sparse/solver/detail/mst_kernels.cuh、cpp/include/raft/sparse/solver/detail/mst_solver_inl.cuh、cpp/include/raft/sparse/solver/mst_solver.cuh。
- 核心结构：按当前分量选择具有全局确定性顺序的最小跨分量边；并查集 CAS 合并；压平颜色；重复直到完成。当前检出源码采用 ECL-MST 风格的工作列表过滤及确定性键，不再采用 refs.toml 描述中旧式的随机权重扰动。
- 原实现处理对称 CSR，返回 COO 边集合，使用 raft/rmm 资源与工作列表，还可抽样轻边前缀。本题输入是连续稠密矩阵且只需标量结果。
- 移植：用每行一个 256 线程 block 的连续访问扫描取代 CSR 工作列表；block 共享内存归约行候选，再 atomicMin 归约分量候选。保留正权重的位序与唯一无向边序号组成的 64 位键，两个方向统一使用 min(u,v)*n+max(u,v)，同权重不会形成任意选边环。
- 为避免 32 位边序号溢出，n>65536 时使用 seed 便携宽键路径的两遍思路：先按权重取最小，再按匹配权重的 64 位边序号取最小。公开四个尺寸走单遍键路径；本轮增加下述自适应压缩边表，分支由索引表示范围及实际边数决定。
- 合并时显式跳过互指选边的重复方向，再用原子 CAS 将较大根挂向较小根。并发 find 使用原子读取；颜色只在合并后的独立 kernel 更新。去掉原有非原子并发 path-halving，避免数据竞争。
- 不抽样，不使用框架头文件、排序或权重扰动。本轮重新采用压缩边工作列表。权重按成功合并记入每分量独占槽，以 FP64 累加，最后一次转换为 FP32；合并数不等于 n−1 时输出 +inf。
- 每轮至少将每个尚未完成的连通块中的分量数减半，因此运行 ceil(log2(n)) 轮足够；无跨边的分量自然不再变化。固定轮数仅依赖 n，避免主机读取输入相关的收敛状态。
- seed 不是 GEMM，没有矩阵乘法 tile、warp tile 或双缓冲结构可保留；这里保留的是图算法的数据流和并查集结构。

### oracle 结构核对

- 仓库：gunrock/gunrock，role=oracle，Apache-2.0。
- commit：845c062d40afabc72d129634c556d7d72bb7c68c。
- 文件：vendor/refs/gunrock__gunrock/include/gunrock/algorithms/mst.hxx；refs.toml 另列 examples/algorithms/mst/mst.cu 为调用示例。
- 阅读其分量最小权重、边编号 tie-break 和互指去重数据流作交叉核对；没有复制 Gunrock 代码或引入框架依赖。

## 边界与验证范围

- n≤1 输出 0；忽略自环和零值缺边；部分 block 的顶点索引、行内非整除长度均有界限检查。
- 处理同权重、孤立点、多个连通块和任意题面正整数权重，不假定生成器保证连通或权重只在 1…20。
- 索引容量与 seed 一样采用 int 顶点编号，矩阵偏移及边编号使用 size_t/64 位；覆盖所有公开尺寸及 H20 可容纳的稠密矩阵。
- 本机未发现 nvcc 或 nvidia-smi，不能在此验证 CUDA 编译、GPU 正确性和性能。最终静态检查见 round_report.md。

## 本轮 H1：一次压缩 + 边表 Borůvka

- 采用 insights H1 的一次压缩路线，保留 RAFT seed 的分量最小边、确定性键及 CAS 合并，不引入依赖权重 1…20 的桶排序/Kruskal。只读上三角一次，合并访存的标量加载，每 warp 用 ballot、popc、一次 atomicAdd 预留连续槽，保存 8 字节 (FP32 权重位, 32 位边编号)。不是 float4 路径，不额外叠加向量化假设。
- n≤65536 时分配 min(n(n−1)/2,16n) 个槽。计数器持续记录全部实际边数，写入有容量检查。实际边数不超容量时，后续每轮遍历边表，为两个不同端点分量 atomicMin；溢出时完整重扫原始矩阵，绝不使用截断列表。容量预算不构成输入稀疏性假定；n>65536 保留原宽键路径。
- 压缩 kernel 结束后同一默认 stream 的扫描才能读计数器/边表；本轮调用内列表只读，无跨调用缓存。稠密回退采用 CTA 跨行循环，partial[] 每次复用前所有线程均经过 __syncthreads；没有 producer/consumer warp 流水线或具名 barrier。
- 所有公开参数核对：n=1024/2048/4096/6144，FP32 连续对称矩阵，0 缺边，正整数权重；生成器边数 3071/6143/12287/18431，均小于容量 16384/32768/65536/98304。轮数仍为 10/11/12/13，与固定种子无关。n=4 样例总重 10。n≤1、同权、非整除尺寸、孤立点、断连图、权重超出 20 的路径均保留。rtol=1e-4、atol=1e-3，不利用容差。
- 预测总耗时 650 μs（原 4260 μs，约降 85%）。原四形状完整矩阵读取约 2.995 GB，变为约 119.5 MB 的上三角读取加约 3.9 MB 的重复边表读取；实际时间还包括扫描利用率、原子争用、现有固定轮数的启动及收尾。
- 已运行 lint：ok=true、violations=[]；preflight：lint 通过、rules=[]，编译 status=unavailable，缺 nvcc。harness.local 导入即因缺 PyTorch 失败，未运行 GPU。harness.sol 不支持本题 slug，不能输出本题 SOL 估计。
- 只读 C++ 审查未发现具体问题。另运行 109 个纯主机算法模型对比独立 Prim，包括 9 个容量溢出回退；覆盖随机 warp 预留顺序、随机合并顺序、同权、断连、非整除尺寸、权重 21/99/1001。结果一致，但模型不是编译后的 CUDA 正确性证据。

## 本轮重新实现 H1（前次平台工具错误后，从保留基线出发）

- 本轮开始时 solution.cu 是逐轮稠密扫描基线，并非上文记录的未测 H1 文件；本轮仅重新实现一次压缩边表这一结构性假设，不把前次 HARNESS_ERROR 当作性能反证。
- compact_edges 每行一个 CTA，从包含对角线的对齐块开始，仅加载 col>row 的元素。每个完整 warp ballot，lane 0 原子预留 popc(mask) 个槽，shfl 广播偏移，popc 前缀计算唯一槽位。非整除 n 的尾 warp 仍全员执行集体指令。
- 保留正 FP32 权重位与唯一上三角边编号组成的 64 位键，不限制权重范围，不采用生成器专用的 1…20 桶。scan_rows 在边表完整时对每条跨分量边的两端做 atomicMin，后续 CAS 合并和颜色压平保持基线结构。
- n≤65536 时边表容量为 min(n(n−1)/2,16n)，计数始终累计所有正边。最大上三角边数 2147450880，可由 unsigned int 表示；最大上三角编号 4294901759，适合键的低 32 位。溢出时不读任何截断边表，完整扫描稠密输入；该路径 CTA 跨行复用 partial 前有 CTA barrier。n>65536 保留原两遍宽键算法，短路条件不会解引用其空 edge_count。
- 公开测试逐项核对：入口 const float* / float* / size_t；FP32 连续行主序、对称、0 缺边、正整数边权；n=1024/2048/4096/6144；实际边数分别 3071/6143/12287/18431，容量分别 16384/32768/65536/98304，固定 Borůvka 轮数分别 10/11/12/13。n=4 样例应为 10。n≤1 输出 0；忽略自环；同权以唯一边编号确定次序；不连通按 def.py 输出 +inf，修正此次基线残留的 −1。双精度累计后转 FP32，不利用 rtol=1e−4、atol=1e−3 放松算法。
- 所有列表与计数均为调用内工作区，每次重建并释放，无跨调用输入/结果缓存。压缩、边表读取、合并、颜色压平在同一默认 stream 顺序执行，无 producer/consumer 流水线。
- 最终 lint：ok=true，violations=[]。preflight 源 SHA 37f41d54bcc096ee0d291579ab10ca7c0ebb8c6497ccfbb925b9218e971ffe27，编译 unavailable（缺 nvcc）。evolve check 无 error；唯一 warning elected-publish-without-warp-sync 是槽位预留的误匹配：atomicAdd 不发布完成数据、不释放供同伴复用的资源，边表消费者只在该 kernel 完成后运行，warp offset 经 shfl_sync 广播。
- harness.local all 在导入阶段因缺 PyTorch 退出，未执行任何 GPU case；harness.sol 不支持本题。独立只读 C++ 审查无具体问题，但不能代替 nvcc 编译或 GPU 正确性。上文 109 个主机模型用例属于前轮，不作为本轮文件的运行证据。本轮无 GPU 实测。
- 预测仍为总计 650 μs：重复矩阵读取约 2.995 GB 变为单次上三角约 119.5 MB 加重复边表约 3.9 MB，预计主要收益来自 n=4096/6144。密图溢出会增加一次预扫描且回退扫描网格更小，可能回退；此对照不改变正确性。

## 本轮 H1 重建记录（r2 平台 HARNESS_ERROR 后）

- 当前父代仍为稠密扫描基线；前两轮工具错误没有产生 H1 的性能观测。本轮继续 insights 排名第一的压缩边表假设，未叠加桶排序、持久 kernel、精度拆分或向量化。
- 一次上三角扫描，用完整 warp ballot/popcount 及聚合 atomicAdd 写 8 字节键；n≤65536、容量 min(n(n−1)/2,16n)。计数器记录全部边，最大 2147450880；低 32 位编号最大 4294901759。所有写入有容量检查，计数超容量即完整扫描原矩阵，绝不消费截断列表。n>65536 用原宽键两遍算法，短路条件不访问空计数器。
- 公开参数逐项核对：连续 FP32、对称、0 缺边、正整数边权；n=1024/2048/4096/6144，容量 16384/32768/65536/98304，生成器边数 3071/6143/12287/18431，Borůvka 轮数 10/11/12/13。未限制权重为 1…20；同权用唯一边编号确定顺序；样例 n=4 的预期为 10；n≤1 输出 0，非整除尺寸全 warp 仍参与同步指令。断连结果由基线 −1 修正为 def.py 的 +inf；输出 FP32，FP64 累计，不利用 rtol=1e−4、atol=1e−3 放松算法。
- kernel 间默认 stream 顺序保证压缩全部写完后才读列表；列表本次调用只写一次，每次重新构建并释放，无输入/结果缓存。稠密回退跨行复用 partial[] 前有 CTA barrier。elected-publish-without-warp-sync warning 不适用：atomicAdd 只预留新槽，不发布数据或释放共享资源，shfl_sync 广播槽起点，消费者须等整个 kernel 完成。
- 当前源 SHA：8a48f87beceac76256f039d59d4db8b2c8f4874456ae58d0f02d64472cde82f2。lint ok=true、violations=[]；evolve check ok=true，仅上述 warning；preflight 编译 unavailable，缺 nvcc。harness.local all 在导入阶段因缺 PyTorch 退出，未运行 GPU case；harness.sol 不支持该 slug。只读独立 C++ 审查未发现具体问题，但不替代实际 CUDA 编译或 GPU 验证。前轮主机模型测试不计为本轮证据。
- 预测总计 650 μs，相对 4260 μs 降约 85%；四 shape 重复矩阵读取约 2.995 GB 变为单次上三角约 119.5 MB 加边表约 3.9 MB。该流量估计不是 NCU 实测，HBM/L2、原子争用、固定轮数启动及串行 finish 的占比仍待同候选逐 shape 计时区分。总计≥3834 μs 即未达本轮 10% 门槛；大 shape 未明显提速则否定重复矩阵扫描主导的解释。稠密容量溢出增加预扫描且回退 CTA 较少，可能变慢。

## r5：按 insights H1 原样重提 r3 候选

- solution.cu 直接用 archive/candidates/min-spanning-tree/1795606376080248000.cu 覆盖，未做任何修改。源 SHA 8a48f87b… 与上一节记录一致。
- 重新核对 def.py：图不连通时 Prim 返回 inf，allclose(inf, inf) 为真，与候选输出的 +inf 一致；容差为 rtol=1e-4、atol=1e-3。
- lint ok、violations=[]；evolve check ok，只有上述已说明的 warning；preflight 编译 unavailable（本机缺 nvcc），本轮没有在 GPU 上运行。
- 提交前请确认平台的 CDP 提交层（`Browser.setDownloadBehavior` 错误）已修复，否则这一轮名额又会浪费。

## r6：在 r3 边表候选上叠加 H2（单 CTA Borůvka）

- 证据：r5 证据 JSON（archive/evidence/min-spanning-tree/1795606924414247000.json）显示 r3 源（8a48f87b）平台 **ACCEPTED 4/4，1690 μs**（201/308/490/687），判 invalid 仅因 submission ID 重复（cached）。故本轮以 r3 源为起点，不重提相同 SHA。
- 剩余耗时分析：n=1024→6144 增加约 486 μs，而压缩只多读约 70 MB（约 25 μs），边表轮次可以忽略。最可能的来源是 `finish<<<1,1>>>` 单线程串行读取 n 个 double/size_t（约 0.09 μs/元素 × 5120 ≈ 460 μs，数量级吻合），再加上每轮 4 次启动 × 10–13 轮和每次调用 8 次 cudaMalloc/cudaFree。
- 改动：n ≤ 12288 时，压缩后只启动一个 1024 线程 CTA 的 `mst_single`。comp/link/minimum 放在共享内存（16n B，n=6144 时 96 KB）；每轮对边表做 shared atomicMin（4 路展开 __ldg），挂接互指对中较大的根，pointer jumping 由 `__syncthreads_or` 控制收敛，轮间收敛即退出（不再固定 ceil(log2 n) 轮）。权重 FP64 逐线程累加，最后 warp shuffle + 块归约，合并数 ≠ n−1 时输出 +inf。边表和计数器作为调用间复用的 scratch（只复用缓冲区，每次调用都 memset 计数并重建，不缓存输入或结果）。溢出（实际边数 > 16n）时，单 CTA 内全矩阵重扫（结果正确，但很慢；公开用例不会触发）。n > 12288 或 workspace 失败时回退 r3 原路径。
- lint ok；preflight 只有已知 elected-publish 误报（line 73，原因同前）；本机无 nvcc，未编译。scratch/model_single.py 是轮逻辑对 Prim 的主机模型，本轮执行未获批准，**没有运行**。

## 待人类确认

1. 不连通输出存在来源差异：平台题面为 −1，同源 def.py 为 +inf。本轮用户已明确 def.py 优先，已对齐 +inf，当前无需再确认；若平台更换语义来源需重新核对。
2. 同源 def.py 的 is_exact=True 与其实际近似容差比较不一致。本轮不利用容差改变算法，保留真实 MST 权重并最终转换为指定 FP32 输出。
3. 平台未列 n≤1 的测试或定义细节；采用标准空树权重 0，与同源参考的边界行为一致。

## r8：H2 的并行收尾子假设
- 当前冠军为已验证的边表 Borůvka；本轮只把 finish 单线程串行扫描改成 256 线程两级归约，不改压缩、轮次、合并、分配或回退。
- 目标是消除每元素串行加载延迟：相邻线程合并读取 sums/counts，FP64/U64 局部累计，全 warp shuffle → 共享槽 → CTA barrier → 第一 warp 归约；只在最终转 FP32。
- n=1024/2048/4096/6144、样例 n=4、非整除尺寸、n≤1、同权、断连 +inf、大权重和密图回退语义逐项核对；没有依赖权重 1…20 或固定种子。
- 预测总计 950 μs（父代 1690 μs，下降约 44%）；若≥1521 μs 未达本轮门槛，若大 n 节省不明显更大则反对串行加载主导解释，替代解释为固定启动/分配同步主导。
- lint 无 error；preflight --check-only 无 error。仅原 compact_edges 槽位预留 atomicAdd 的已知 warning，非数据发布，消费者在 kernel 完成后读取。
- 本轮没有 nvcc 编译或 GPU 实测；预测待平台验证，不把静态检查视为运行正确性或性能证据。
