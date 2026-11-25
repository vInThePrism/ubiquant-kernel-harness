# Matrix Nth Power 移植笔记

## 本轮 H2：用共享内存容量换取独立 CTA 驻留

- 正式父代仍是 r1 FP32 SIMT（10310 μs）。本轮采用归档 r45 `1795623885572108000.cu` 的完整 BF16x3 WGMMA 实现，再仅实现 insights H2：大矩阵从双 warpgroup、128×64、4 stage 改为单 warpgroup、64×64、3 stage，保持 INFLIGHT=1；没有叠加 TMA、精度改变或 epilogue 改动。与 r45 的差异仅为此驻留策略及 schedule。保留原 MIT 声明。
- 排名更高的 H1 已有 r47 单次平台观测 3070 μs，相对 r45 的3080 μs几乎持平，未达到2750 μs预测，因此不原样重试。H2 预测2980 μs（2048斜率约413 μs，其他六例约500 μs）；相对正式父代预计降低71.1%，相对r45仅3.2%、相对r47约2.9%。本轮的≥10%资格依据明确是当前正式父代，不能宣称H2本身相对前沿已有≥10%预期。预测置信度低；历史平台观测没有独立复测和源码归属核验，仍不当成正式保留。
- 动态shared由197632 B降为99328 B，每CTA由256线程降为128线程；2048的CTA数512→1024，共享容量允许2 CTA/SM（不是实际occupancy实测）。每输出tile更小会增加B的重复读取，cp.async lookahead由2降为1也可能减少隐藏访存延迟，足以抵消驻留收益。512/1024路径和mma.sync回退与r45不变。
- 同步：大路径LOOKAHEAD=1。全体线程先cp.async.wait_group 0、proxy fence、CTA barrier，再读stage kt；上一轮wgmma.wait_group 1保证至kt−2的读已退休。本轮预取写(kt+1)%3，恰是(kt−2)%3；仍在飞的kt−1和当前kt使用不同slot。末尾wgmma.wait_group 0后才读累加器。无新增warp角色、mbarrier或具名barrier，保留schedule v1并重新emit常量。声明描述大路径；小路径pending_groups=1已在注释注明。
- 逐项核对def.py：ABI、连续行主序、矩阵整数幂、rtol=1e−4/atol=1e−3均保持。512与1024的n=2/4/8各执行1/2/3次原小tile平方；2048的三例各执行1/2/3次新大网格平方。4×4,n=3仍为A²·A；size=0返回、n=0单位阵、n=1复制、一般奇数指数、padding尾部、输出边界及input==output处理继承r45。BF16高/残差拆分与三项乘积顺序不变。
- 验证：lint通过、violations=[]；check-only emit成功；完整preflight的rules=[]，但编译status=unavailable（缺少nvcc）。harness.sol不支持matrix-power，返回invalid choice，不能给出该题SOL估计。无本地GPU正确性、计时、SASS或NCU。
- 纯标准库CPU检查：64×64的4096个输出坐标恰好覆盖一次；swizzle逐行地址双射、padding整除、九组路径分派、1026个指数的乘法计数及三槽复用不等式均通过。BF16x3/FP32的4×4样例模型最大绝对误差7.152557373046875e−6，通过参考容差。该模型不模拟真实GPU累加顺序，九组大矩阵没有新增数值实测。
- 独立C++只读审查未发现CRITICAL/HIGH问题，指出schedule只适用于大路径的说明已补充。审查同样不包含CUDA编译或GPU实测。没有新的题意歧义；未调用平台、未提交git。

## 接口、类型与布局

与平台 starter.cu 完全相同的导出 ABI：

```cpp
extern "C" void solution(const float* input_matrix, const size_t n,
                         float* output_matrix, size_t size);
```

两个指针都指向 GPU 内存。输入、输出各有 `size * size` 个 FP32 元素，连续行主序，元素 `(i,j)` 的偏移为 `i * size + j`。`n` 是非负整数指数，`size` 是方阵边长，二者均为主机端按值传入的 `size_t`。

## 数学语义与数值核对

输出为矩阵乘法意义的 `A^n`，不是逐元素乘方。`n=0` 输出单位阵，`n=1` 复制输入。矩阵乘法为 `C[i,j] = sum_k A[i,k] * B[k,j]`。实现使用 FP32 乘加与 FP32 中间矩阵，二进制幂的乘法结合次序可能与逐次乘法不同。

已只读核对本地 `vendor/refs/tensara__problems/problems/matrix-power/def.py`：参数列表与 starter 一致，参考语义是标准矩阵整数幂；关闭自动混合精度，结果不是逐位比较，逐元素接受条件为 `abs(actual-expected) <= 1e-3 + 1e-4 * abs(expected)`。计分输入由小幅随机矩阵加对角项生成；解不依赖该生成方式、种子或输入取值。

## 全部已列用例

| 边长 size | 指数 n | 矩阵形状 |
| --- | --- | --- |
| 512 | 2 | 512 × 512 |
| 512 | 4 | 512 × 512 |
| 512 | 8 | 512 × 512 |
| 1024 | 2 | 1024 × 1024 |
| 1024 | 4 | 1024 × 1024 |
| 1024 | 8 | 1024 × 1024 |
| 2048 | 2 | 2048 × 2048 |
| 2048 | 4 | 2048 × 2048 |
| 2048 | 8 | 2048 × 2048 |

同源定义另外提供 `size=4, n=3` 的块对角矩阵样例。题面允许任意非负指数，未给边长的通用上限；实现还覆盖 `n=0/1`、奇数指数和 tile 不整除的边长，并将 `size=0` 作为空输出处理。

## 分值与标程

本地平台题目文本对应 `practice-2026-11-25`，基础分 1000，最高分 1500，标程总 GPU 耗时 `4.06652 ms`。计分为 `1000 * min(1.5, 4.06652 / total_gpu_ms)`，最终保留四位小数。problem.toml 的 base 已为 1000.0，保持原值，新增 `t_std_ms = 4.06652`。

## 实现约束与本次方案

- 仅使用 CUDA C++ 和 CUDA/标准头文件，自包含，不调用第三方 GEMM 库，不引入 CUTLASS、CuTe C++、Thrust 或 Triton。
- 平台题面本身未要求特定乘法算法或混合精度；本次保留 seed 的普通 FP32 SIMT GEMM，没有引入 TF32 或 tensor core 路径。
- 不缓存输入或结果，不针对固定 shape/种子分支。临时矩阵由本次调用分配、使用后释放，乘法输入与目标互不重叠。额外支持输入与输出指针完全相同的情况；不约定任意部分重叠的视图。
- 没有 warp 角色流水线、手写 mbarrier 或 sm_90a 专有汇编；H0 添加同步单 slot 的 @schedule v1 声明，四个 warp 同时承担搬运和计算。
- 二进制幂从 A 开始，计分指数 2、4、8 分别只需 1、2、3 次平方。一般正指数需要 `floor(log2(n)) + popcount(n) - 1` 次 GEMM。
- GEMM 在 H0 改为 128×64×16 block tile、128 线程、4 个 64×32 warp tile、WNITER=2、TM=8、TN=4；共享内存中的 A 转置排列以及寄存器子块累加不变。完整且对齐的四元素段使用 float4 读写；边缘零填充、逐元素受保护写回。输出直接覆盖，不读取未初始化的旧输出。
- `n=0` 用单位阵 kernel，`n=1` 设备复制；中间幂矩阵在两个缓冲区之间轮换，最后一次乘法尽可能直接写输出。

## 参考来源

### 实际移植的 seed

仓库 `siboehm/SGEMM_CUDA`，commit `5a7dcc513d951ba764d51bc9d587b3163f3a894d`，MIT，版权 `Copyright (c) 2023 Simon Boehm`。实际复制并改写：

- `src/kernels/10_kernel_warptiling.cuh`：共享内存加载、warp/线程坐标映射、寄存器加载和外积累加结构。
- `src/runner.cu` 的 `runSgemmWarptiling`：原配置中的 tile、warp tile、线程数和寄存器子块参数。

上游处理一般 `alpha * A*B + beta * C`，示范内核假设整除且使用对齐向量加载，runner 还有外部库依赖；本题需要无依赖的方阵幂和完全覆盖的输出。移植删除无关 include 与 alpha/beta 的更新逻辑，增加边界/对齐检查与零填充，索引使用 size_t，加入二进制幂主机调度、单位阵和复制分支。文件头保留完整上游 MIT 许可与版权。kernel 10 本身是单 stage 共享内存方案，本次未混入 kernel 12 的双缓冲架构；保留所选 kernel 的核心结构。

### 语义参考与未采用的 oracle

`tensara/problems` 的 `problems/matrix-power/def.py` 与 `problem.md` 仅用于核对接口、样例、用例、容差及数学语义，没有复制代码。refs.toml 的 spec 项记录过检出失败，但本地文件实际存在；当前本地仓库 HEAD 为 `5adad3f4874dadf554aa20a7eed5c3aa52e1e08a`。spec 参考未声明许可证，按只读处理，不把该 HEAD 视为已证实的平台部署版本。

`NVIDIA/cutlass` 的 oracle 条目固定 commit 为 `5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee`，BSD-3-Clause；本次未移植其代码。

## 待人类确认

没有阻塞数学语义或 ABI 的歧义。以下是证据与验证范围的限制：

- spec 本地文件可读，但 refs.toml 的失败记录尚未更新；本轮不修改参考元数据。其版本与当前平台部署是否完全一致，仍需平台评测确认。
- 当前本机没有 nvcc / H20，未进行 CUDA 编译、GPU 数值验证或计时。lint 不能代替这些验证。
- 题面未约定分配失败的错误返回协议，入口为 void；临时分配失败时本实现直接返回。

## H0：缩窄 N tile，降低寄存器压力（本轮候选，未测量）

- 本轮 `insights.md` 和 `refs.toml` 不在当前工作区，`wins_traps.md` 为空；依据唯一基线及可读的 kernel-10 上游源码提出 H0，继续使用已有 MIT seed 结构。
- 只改 GEMM tile 配置：BM=128、BN=64、BK=16、WM=64、WN=32、WNITER=2、TM=8、TN=4、128 线程；所有尺寸使用相同配置，无 shape 特判。
- WMITER=1、WSUBM=64、WSUBN=16，每线程累加数组从 128 项降至 64 项，regM 保持 8 项，regN 从 16 项降至 8 项。实际物理寄存器数、spill 和 occupancy 尚无编译或计数器证据。
- 共享内存从 16384 B 降至 12288 B；512/1024/2048 方阵的 GEMM CTA 数分别从 16/64/256 增至 32/128/512。代价是 A tile 在 N 方向重复加载次数加倍；相同 GEMM 的逻辑全局读取总量增加约 50%，实际 HBM 流量取决于缓存。
- 两个原有 CTA 屏障分别实现 ready（所有 shared store 完成后开始读）和 reuse（所有 reader 完成后允许下轮覆盖）；不新增异步机制。每个输出的 K 累加顺序、FP32 精度及幂运算顺序不变。
- H0 预测总时间 9500 μs；主要受益应为 2048，512 是复用与 CTA 开销的对照。若 2048 三个指数均无改善，则本次 tile 收缩未能转化为有效吞吐，不能据此直接断言 occupancy 已提升。
- `preflight --check-only --emit` 成功生成常量；最终 lint 为 `ok=true`、零违规，preflight rules 为空。完整 preflight 已尝试，返回 `unavailable: nvcc`，未完成 CUDA 编译、GPU 数值验证或 H20 计时。
- 主机端索引枚举确认一个 CTA 的 A 共享 tile 2048 项、B 共享 tile 1024 项、输出 tile 8192 项均恰好覆盖一次；独立静态代码审查未发现新问题。这些检查不能替代 GPU 数值验证。
- 当前 `harness.sol` 的题目列表不含 matrix-power，命令返回参数错误；本轮无该工具的 SOL 结果。

## H1：A 共享 tile 的 XOR swizzle（本轮候选，未测量）

- 当前工作区仍无 `insights.md` / `refs.toml`，`wins_traps.md` 为空；根据已验证父代 `9cfbb3941568` 的源码及逐 shape 平台时间独立提出 H1。继续沿用 kernel-10 MIT seed，不移植其他实现。
- 唯一改动为 A 共享布局：逻辑 `(k,row)` 的物理偏移从 `k*BM+row` 改为 `k*BM+(row ^ ((row&32)>>3) ^ ((k&12)<<1))`。四处 producer store 和 consumer load 统一调用 `sharedAIndex<BM>`；加静态断言保证 BM 为 64 的倍数。该映射在每个 64 行组内部为可逆置换。
- 假设依据是源码级标量 bank 模型：当前四元素全局读拆成四条 A 共享标量写时，每 warp 的 32 个地址落在 8 个 bank 上（4 路冲突）；计算阶段每条 A 标量读的 8 个不同地址落在 4 个 bank 上（2 路冲突，重复地址按广播计）。新映射的两者均为 1 路。此结论不是 SASS 或 NCU 观测，实际宽指令和拆分事务必须由平台编译与计数器核对。
- BM/BN/BK=128/64/16、128 线程、4 个 64×32 warp tile、每线程 64 个累加器、12288 B 共享内存均不变。B 布局、全局向量读写、K 顺序、FP32 运算及矩阵幂调度不变。仍使用原来的两个 CTA 屏障分别保障 ready 和 reuse，没有异步拷贝或角色流水线。
- 父代 2048 三例合计 8510 μs，约占 10310 μs 的 82.5%。预测新总时间 9300 μs（约降低 9.8%），2048 的 power=2/4/8 分别约 1250/2500/3750 μs，其余约 1800 μs；512 是地址计算开销相对更突出的回退对照。若 2048 三例无改善，或实际 shared excessive wavefronts 没有下降，则不支持该机制。替代解释包括 FP32 FMA 吞吐、依赖延迟、全局读停顿主导，或新增地址指令/寄存器压力抵消冲突收益。
- 已运行主机地址模型：每 K 切片的行映射均为双射且自逆；CTA 的 2048 项 A 共享数据恰好写一次；size=1/4/15/16/17/31/63/65/127/129 覆盖所有相关 M/K tile，704512 次 consumer 读取全部符合源坐标或越界零填充。模型不能替代 CUDA 数值测试。
- `preflight --check-only --emit` 已同步 schedule 常量；lint `ok=true`、零违规；完整 preflight 的 lint 和规则通过（`rules=[]`），编译返回 `unavailable`，原因为缺少 nvcc。本机未发现 nvidia-smi，未运行 GPU 正确性测试、H20 计时或 NCU。`harness.sol --problem matrix-power` 仍因不支持该题返回参数错误。
- 独立 C++ 只读审查未发现该改动的越界、布局不一致或同步缺陷；提示实际 shared-load 宽度、地址计算、编译器提升及寄存器分配均可能影响收益。未调用平台、未提交 git。

## H1：FP16 Tensor Core 平方链（本轮候选，未上 GPU）

- 采用 insights.md 的 H1 核心精度与执行单元假设：power-of-two 指数使用 FP16 输入/中间矩阵、`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` FP32 累加、最后一次输出 FP32。n=0/1、非二次幂指数沿用原 FP32 路径，size=0 不访问内存；4×4、n=3 样例仍走 FP32。所有 512/1024/2048 × n=2/4/8 共九个计分参数分别执行 1/2/3 次平方，无固定 shape/seed 分支。
- 参考本地 Bruce-Lee-LY/cuda_hgemm 的 mma_async_stage3.cu 的 warp/subtile 与 ldmatrix 组织，保留归属及 MIT 条款；没有复制未声明许可的 def.py。原参考使用 FP16 累加且 B 是列主序，本实现改为 FP32 累加及行主序 B 的 x2.trans load。
- 为单独检验 Tensor Core 替换，本轮没有同时实现 H1 的 cp.async 三级流水线。CTA=128×64×32、4 warp，各 warp=64×32，64 个 FP32 累加器/线程。As=128×40 half、Bs=32×72 half，合计14848 B，行尾 padding 使每行16字节对齐。单共享 slot，两个普通 CTA 屏障分别保障所有 store 完成后读取、所有 reader 完成后覆盖；没有角色分工、异步协议或 sm_90a 专有指令。
- 入口转半精度后在两个 half 矩阵中轮换，最后输出 FP32，临时区每调用分配和释放，不缓存内容；输入输出完全重叠也安全。边缘补零，尾部受保护写回；全局 uint4 读取仅在 size 为8的倍数且向量完整时使用，其余逐元素加载。
- 主机枚举确认一个 CTA 的8192个输出恰好覆盖一次；A/B 的4096/2048个有效共享元素各写一次；平方链 n=2/4/8/16/32/64 的指数及轮换检查通过。独立只读审查确认 A x4、B x2.trans、FP32 accumulator 坐标、对齐及同步静态一致。
- NumPy FP32 GEMM、每次输入显式舍入 half 的模型（随机种子20261125，输入按 def.py 分布，但并非平台随机样本）覆盖全部九组。max_abs_error：512 的2/4/8次幂分别1.1262e-5/6.8842e-7/8.8767e-9；1024 分别1.5421e-5/1.3085e-6/5.1474e-8；2048 分别1.7578e-5/3.3386e-6/3.5082e-7，全部满足1e-3+1e-4*abs(reference)。CPU BLAS 的累加顺序与 GPU MMA 不同，不能替代 CUDA 正确性验证。
- `harness.lint` 零违规；`preflight --check-only --emit` 成功同步声明；完整 preflight 的 lint/rules 通过，但 CUDA 编译 `unavailable: nvcc`。本机无 nvidia-smi，未运行 CUDA、H20 计时或 NCU。harness.sol 当前不支持 matrix-power，返回参数错误。
- 预测总时间3000 μs，相对10310 μs约减少71%；2048三例预计合计约2400 μs，512因32个CTA及转换/分配开销是回退对照。同步屏障、shared bank 冲突、FP16转换及实际寄存器占用可能使预测偏乐观。

### 待人类确认：H1 的精度适用范围

- insights 明确建议本题使用单份 FP16 表示，def.py 列出的输入分布在本轮模型中通过；但这不是任意 FP32 输入的精度保证。独立审查给出确定反例：size=512,n=2,A=300.1f*I，FP16将300.1舍入300，输出90000，FP32参考约90060.01，误差约60超过约9.007的容差。较大幅值还可能产生FP16溢出。当前实现没有依赖数据值筛选测试或跳过计算。
- 若要求通过 def.py 生成分布以外的任意幅值输入，应拒绝本候选，并修订 H1 为带精度补偿/范围处理的方案；本轮不把第二个精度修正假设混入候选。平台正确性尚待驱动验证。

## H1 修订：3xTF32 GEMM，保留 FP32 中间矩阵（当前轮候选，未上 GPU）

### 单一假设与实现计划

- 从 insights 的 H1 选择“由 SIMT 转向 Tensor Core”，但不重交已知存在幅值反例的单份 FP16 方案。唯一结构性改动是 GEMM 的精度/执行单元：用 TF32 高位及残差的三项乘积替代普通 FP32 外积，主机幂算法、分配及 FP32 中间矩阵不变。不增加异步流水线、持久 kernel 或调参搜索。
- 方案是 `h=round_tf32(x)`、`l=round_tf32(x-h)`，计算 `Al*Bh + Ah*Bl + Ah*Bh`，只省略二阶小量 `Al*Bl`。TF32 使用 FP32 指数范围，避免原 FP16 方案的常见幅值溢出限制；这仍是近似 GEMM，不是任意病态输入的逐位精度保证。
- 实现步骤：核对 def.py 的全部参数/容差 → 移植已有 MIT 参考的 warp/subtile 组织并写入三项 MMA → 枚举覆盖和主机数值模型 → lint/preflight → 独立只读 C++ 审查及报告。按本轮文件范围限制，将设计和计划写在此处，不新建其他仓库文件，不提交 git。

### 结构与来源

- `tensorGemm` 的 CTA=128×64×32，128线程、4warp、warp=64×32，64个 FP32 accumulator/线程。使用普通 sm_80 起即可执行的 `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`，不含 sm_90a 专用指令。源操作数先 `cvt.rn.tf32.f32`，再显式转换残差；不依赖隐式截断。
- As=128×36 float、Bs=32×68 float，共27136 B，行尾padding保障 float4 对齐。全体warp同步装载一个slot；第一个 CTA 屏障保证所有store完成后才能读，第二个保证所有reader结束后才能覆盖。没有角色分工、mbarrier、phase位、具名barrier或异步拷贝。
- 保留 Simon Boehm kernel-10 seed 作为 size<16 的普通 FP32 fallback；新路径沿用 Bruce-Lee-LY/cuda_hgemm 的 warp/subtile 思路，文件头补充 MIT 版权归属。只读参考 NVIDIA CUTLASS example 27 的 3xTF32 算法说明，没有复制其代码或引入其头文件。refs.toml 在本工作区缺失，不改元数据。
- size>=16 使用同一个有边界保护的 Tensor Core GEMM，不按测试尺寸、指数、种子或数值选择精度。size<16 维持SIMT避免极小矩阵的Tensor Core铺排开销。输入输出及中间矩阵均为FP32，无额外转换kernel或half工作区；每次GEMM完整重算，不缓存输入或结果。

### 语义与参数逐项核对

- ABI 维持 `solution(const float*, const size_t, float*, size_t)`，行主序连续方阵，计算矩阵幂，非逐元素幂；def.py 的逐元素容差仍为 `1e-3 + 1e-4*abs(reference)`。
- 512×512：n=2/4/8 分别为1/2/3次 Tensor Core 平方；1024×1024：同样1/2/3次；2048×2048：同样1/2/3次。所有中间及最终结果写FP32。
- 4×4、n=3的块对角样例保持原FP32路径；size=0、n=0单位阵、n=1复制不变。非二次幂仍按原左到右二进制幂运行，只替换其中GEMM。K尾部零填充、输出边缘谓词和非16字节对齐的全局输入标量回退均保留。输入输出完全重叠时继续使用互不重叠的临时矩阵。

### 验证与证据边界

- 主机 C++/Accelerate 数值模型（临时文件 `/tmp/matrix-power-tf32-model.cpp`，mt19937种子20261125）按def.py分布构造FP32矩阵并逐次平方，模型在每轮显式TF32舍入高位和残差；全部九组通过。512的n=2/4/8最大误差为2.42144e-8/1.86265e-9/2.18279e-11；1024为3.91155e-8/5.35510e-9/1.96451e-10；2048为7.63685e-8/1.81608e-8/1.51340e-9。全局最大容差比约7.63e-5。
- 额外16×16对角矩阵测试：300.1f*I平方最大误差0.03125（容差比0.00347），70000.1f*I与1e10f*I平方模型均通过。这说明已处理旧FP16的确定反例，不构成任意输入的误差定理。
- 主机模型的CPU BLAS累加及三项合并顺序与GPU按K=8交错MMA不同，随机数也不是平台固定样本；模型仅验证精度方案，不能验证GPU内核正确性。
- Python纯整数枚举确认CTA的8192个输出恰好覆盖一次，As/Bs的4096/2048个有效元素恰好写一次，所有shared向量地址16字节对齐。检查size=16/17/31/32/33/63/64/65/127/128/129/512/1024/2048的grid覆盖，并检查n=2..255、1023/1024/1025及最大64位指数的二进制幂指数和alias缓冲区轮换。
- `preflight --check-only --emit`通过，已同步schedule常量；完整preflight的lint通过、rules为空，但编译返回 `unavailable: nvcc`。本机无nvcc/nvidia-smi，未做CUDA编译、GPU正确性、H20计时或NCU。`harness.sol`仍不支持matrix-power，返回参数错误。
- 独立只读C++审查未发现CRITICAL/HIGH问题，确认TF32 A/B寄存器次序、accumulator坐标、shared对齐、边界、同步和主机调度一致；其验证同样不包含CUDA编译或GPU执行。

### 预测与反证

- 父代总时间10310μs，2048三例合计8510μs、占82.5%。全九组约117.6 GFLOP，3xTF32执行约352.7 GFLOP的Tensor Core工作。按暂定TF32峰值约74 TFLOPS，理想计算下限约4.8ms；该峰值不是本candidate的实测或停止搜索依据。
- 初步预测6500μs，考虑三项MMA、舍入/残差指令、单slot屏障、27136 B共享内存与未知寄存器占用，最终保守预测8000μs（降低22.4%）。2048的n=2/4/8预测约1050/2100/3150μs，512/1024合计约1700μs。512是32个CTA和启动/同步占比高的回退对照。
- 任一平台正确性失败或总时间>=9279μs即否定本轮正确且至少10%收益目标。若2048三例没有明显提速，则不支持三项Tensor Core替换足以改善有效吞吐的解释。替代原因包括TF32实际峰值较低、额外转换/依赖指令、shared bank冲突、占用或同步主导；需要同candidate的SASS MMA opcode和NCU tensor活跃度、shared wavefront及stall原因区分，不能用静态源码推断已达到峰值。
- 本轮没有新的语义歧义；先前单份FP16候选的已知反例由本次精度方案替代，不把旧候选的数值证据视为当前实现的GPU验证。没有调用平台或提交git。

## H2：BF16x3 Tensor Core GEMM（本轮候选，未上 GPU）

- 选 insights H2（不选 H1：单份 FP16 有 300.1·I 反例和溢出风险，人类尚未确认可接受）。`multiply` 在 size>=32 时改走 `bf16x3Gemm`；size<32（如 4×4 样例）保留 kernel-10 FP32 SIMT。幂调度、n=0/1、alias 处理、临时缓冲区均不变。
- 与 insights H2 的偏差：不在 epilogue 写 hi/lo 矩阵，而是在把 FP32 tile 搬进 shared 时拆分（hi=bf16_rn(x)，lo=bf16_rn(x−hi)）。全局矩阵全部保持 FP32，HBM 字节数与 2×bf16 相同，不需要额外 kernel 或工作区。
- 每个 k16 步做 Alo·Bhi + Ahi·Blo + Ahi·Bhi 三次 `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32`，FP32 累加（sm_80 指令，不需要 sm90a 守卫）。ldmatrix x4（A）/ x2.trans（行主序 B）的映射沿用 r2 的半精度布局（b16 布局与类型无关）。
- Tile：CTA 128×64×32，4 warp 按 2×2 排布，每 warp 负责 64×32（MI=4）；当 128 行 tile 的 CTA 数 < 156（2×78 SM）时改用 64×64（MI=2）。各尺寸对应：512→64 CTA（64×64），1024→256 CTA（64×64），2048→512 CTA（128×64）。shared = hi/lo 两份 A(BM×40) + B(32×72)，BM=128 时共 29696 B。单 slot，两个 CTA 屏障（ready/reuse）。
- 精度推算：每个操作数约有 16 位有效位（相对误差约 2^-17）；省略的 lo·lo 项约 2^-18；保留 FP32 指数范围。主机模型 `scratch/bf16x3_model.py` 已写好，但本会话无执行权限，**未运行**。
- lint ok、rules=[]、preflight emit 已同步常量；编译返回 unavailable（本机无 nvcc），所以没有 CUDA 编译、GPU 正确性、计时或 NCU 数据。
- **平台结果（evidence 1795607120661981000）：ACCEPTED 9/9，总 5660 μs，718 分。** 驱动因 "missing distinct submission IDs"（同一 submission 被缓存记录了两次）把它记成 invalid，但这是一次有效的正确性和计时观测。各用例（μs）：512：62.6 / 110.9 / 159.3；1024：129.4 / 254.2 / 377.1；2048：769.9 / 1530 / 2270。2048 每次 GEMM ≈750 μs（BF16 MMA 实际约 69 TF），1024 ≈124 μs，512 ≈48 μs。

## H2b：预拆分 + cp.async 3 级流水线（本轮候选，未上 GPU）

- 基于 r6 源码。输入经 `splitInput` 一次性写成零填充的 P×P hi/lo bf16 平面（P=roundup(size,128)）；非末次 GEMM 的 epilogue 直接写拆分结果，末次写 FP32（带边界检查）。因为 padding 全为 0，主循环和拆分写回都不需要边界检查（填充行和列的结果恰好为 0）。
- 主循环：3 slot 的 cp.async.cg 16B 拷贝，用 wait_group 1 加 __syncthreads 实现 ready/reuse。ldmatrix/mma 的 fragment 映射与 r6 完全相同。tile 选择规则不变（2048 用 128×64，1024/512 用 64×64）。4×4 样例现在也走 tensor 路径；SIMT kernel 已删除。
- 数值与 r6 一致：r6 也是先把 FP32 中间结果写出、再在 staging 时拆分，与在 epilogue 拆分得到的位模式相同。
- scratch 改为跨调用复用的静态缓冲区（3 个拆分矩阵，2048 时 48 MB）。只复用缓冲区，每次调用都重写全部内容，不缓存输入或结果。
- lint ok、rules=[]；编译 unavailable（本机无 nvcc）。预测 3600 μs。
- 待人类确认：driver 把 r6 记为 invalid 的原因是重复的 submission ID，而不是评测失败；建议把 r6（5660 μs）登记为已验证的最优版本。

## r43：原样采用 H2b 候选为 solution.cu
- H2b（1795607382398494000）此前从未被评测（之后 r4x 轮都是 rc=77），而 solution.cu 仍是 r1 SIMT。本轮把它复制成 solution.cu，没有改动。
- 复核：wait_group 1 + 单个 __syncthreads 同时提供 ready 和 reuse 两条边；ldmatrix x4 / x2.trans 的 fragment 与 m16n8k16 布局一致；cp.async 的源和目标都 16 B 对齐（P%128==0，行 stride 80/144 B）；填充区为零，所以拆分写回不需要边界检查；input==output 别名安全；n=2/4/8 与 size=4,n=3 样例都走 tensor 路径。
- lint ok，rules=[]；编译 unavailable（无 nvcc）。预测 4100 μs。
- 待人类确认：驱动的 "当前最优" 仍是 r1（10310 μs），未登记 r6（5660 μs）。

## r44：wgmma BF16x3 主循环（sm_90a 守卫）+ mma.sync 运行时回退（本轮候选，未上 GPU）

- 起点是 r43 源码（evidence 1795623173063066000：ACCEPTED 9/9，4730 μs，859.7 分；driver 因 "missing distinct submission IDs"（第二条是 cached 重复）记为 invalid）。各用例（μs）：512：20.9/38.7/56.7；1024：108.4/212.6/316.3；2048：632.7/1330/2020。2048 每次 GEMM 约 690 μs，按 3×BF16 计约 75 TF，是 BF16 稠密峰值 148 TF 的约 50%。
- 唯一结构改动：张量核路径由 mma.sync 换成 wgmma.mma_async m64n64k16（两个操作数都是 K-major、128B swizzle 的 shared 描述符；LBO=16、SBO=1024；与 pranjalssh/fast.cu 相同的规范布局，只读参考，未复制）。为了让 B 也是 K-major，每个拆分矩阵同时存行主序 hi/lo 和转置 hiT/loT 四个平面：splitInput 改为 32×32 shared 转置 tile，非末次 GEMM 的 epilogue 同时写转置平面。
- tile：P/64×P/128 ≥ 312 时（2048）用 2 个 warpgroup、128×64、4 stage（193 KB，1 CTA/SM，512 CTA，6.56 波）；否则用 1 个 warpgroup、64×64、3 stage（97 KB，2 CTA/SM）。同步与 r43 相同：cp.async.wait_group(S−2) → fence.proxy.async.shared::cta → __syncthreads（ready）；每个 k-tile 末尾 wgmma wait_group 0，所以下一轮屏障后预取覆盖 (kt−1)%S 是安全的（reuse）。
- 正确性兜底：wgmma 全部在 `#if defined(__CUDA_ARCH_FEAT_SM90_ALL)` 内。probeWgmma kernel 在首次调用时读出当前镜像是否带 sm_90a 特性（这是编译产物的属性，与输入无关），没有就走 r43 原样的 mma.sync kernel，所以平台若用 -arch=sm_90 编译，结果仍正确，耗时约等于 r43。
- 数值：拆分方式、三项乘积（lo·hi + hi·lo + hi·hi）、FP32 累加都与 r43 相同，只有 k16 内的累加顺序不同。
- lint ok、rules=[]、preflight --emit 已同步常量；本机无 nvcc，未编译、未上 GPU。
- 待人类确认：driver 仍把 r1（10310 μs）当作最优，没有登记 r43（4730 μs）。平台是否用 sm_90a 编译仍未探测；本候选每个 case 的耗时若接近 r43，就说明走的是回退路径（或者 wgmma 没有带来收益），可以用 `harness.probe` 区分。

## r45：以 r44（平台 ACCEPTED 9/9，3360 μs）为起点，2048 路径保留一个 wgmma 组在飞（本轮候选，未上 GPU）

- r44 evidence 1795623308811677000：ACCEPTED 9/9，3360 μs，1209 分。各用例（μs）：512：16.1/29.4/42.6；1024：69.4/137.3/205.2；2048：481/955/1430。2048 每次 GEMM 约 475 μs，按 3×BF16 计约 108 TF，是暂定峰值 148 TF 的约 73%。r44 的结果说明平台镜像带 sm_90a（耗时明显低于 r43）。driver 仍因 "missing distinct submission IDs"（第二条是 cached 重复）把它记为 invalid，solution.cu 又被重置成 r1。
- 唯一改动：wgmmaGemm 新增模板参数 INFLIGHT。大 tile 路径（WG=2、4 stage，只有 2048 会走）设为 INFLIGHT=1：每个 k-tile 结束时用 wgmma.wait_group 1 代替 0，这样 tensor 管线还在执行第 kt 个 k-tile 时，warpgroup 已经越过屏障、发出预取，并排队第 kt+1 个 k-tile 的 wgmma。cp.async 提前量从 3 降到 2（LOOKAHEAD = STAGES-1-INFLIGHT）。预取写入 slot (kt-2)%4：每个 warpgroup 在第 kt-1 轮末尾执行的 wait_group(1) 已保证这个 slot 不再被读取，第 kt 轮顶部的 __syncthreads 再把两个 warpgroup 汇合。循环结束后先 wait_group 0，再做 epilogue。小 tile 路径（INFLIGHT=0）、mma.sync 回退、拆分方式和数值都与 r44 逐位相同。
- lint ok、rules=[]；本机无 nvcc，未编译、未上 GPU。
- 待人类确认：driver 的“当前最优”仍是 r1（10310 μs），没有登记 r44（3360 μs，平台 ACCEPTED 9/9）；建议把 r44 登记为父代。

## 本轮 H1：独立 TMA producer + 双 WGMMA consumer

### 选择与预测

- 采用当前 insights 排名第一的 H1。实现起点为归档 r45 `1795623885572108000.cu`；正式父代仍为 r1，不能把 r45 的单次 ACCEPTED 9/9、3080 μs 当成独立复测或正式保留。相对于 r45，唯一新增结构是大 tile 的搬运/角色流水线，不叠加 H2 驻留策略或 H3 epilogue 转置改动。
- 继续使用预拆分 BF16x3、128×64×64 tile、四 stage 和一个在飞 WGMMA 组；目标是从计算线程移除逐条 cp.async 的地址计算和发射。预测总时间 2750 μs，相对 r45 单次观测减少约10.7%，相对正式父代减少约73.3%。2048 每次 GEMM 预测约375 μs，三例合计约2250 μs，其余六例约500 μs；这是待测预测，置信度低。

### 实现与同步

- schedule v2：math 在 warp0..7（两个物理对齐的 warpgroup），load 在 warp8，CTA=288线程。load 的 lane0 每轮发出 Ah/Al 的 `(K=64,rows=128)` 和 Bh/Bl 的 `(K=64,rows=64)` 四个 TMA box，合计49152字节。四个buffer各四slot，动态shared共198656字节，仍只容纳一个CTA/SM。
- 所有线程先调用生成的 `KH_PIPE_ab::init`，再按角色分支。producer通过 `producer_acquire` 等待slot复用许可并登记完整事务字节数；math通过 `consumer_wait` 等待四次TMA完成，再读取shared。WGMMA使用与r45一致的BF16、128B swizzle和descriptor。
- 每个math warpgroup完成本轮commit、`wgmma_wait<1>` 后，只调用 `consumer_release(it-1)`；第一轮不释放。最后 `wgmma_wait<0>` 后释放最后一个slot，随后读累加器写回。每个slot收齐8个math warp的arrival后才允许producer覆盖，覆盖许可同时涵盖两个warpgroup。没有手写mbarrier、phase或具名barrier；helper由preflight从声明生成。
- 小矩阵保持r45的64×64、3stage、INFLIGHT=0路径；大tile的TMA描述符编码或shared opt-in失败时回退r45。没有sm_90a镜像时继续使用r43的mma.sync回退。descriptor每次按当前操作数重建，以grid-constant值参数传入，不缓存输入或结果；只复用scratch和编译镜像属性。WGMMA代码仍受sm90a宏保护。

### def.py 语义与全部参数核对

- ABI、连续行主序方阵和非负整数矩阵幂语义保持。参考容差为 `1e-3 + 1e-4*abs(expected)`，不是逐位比较。BF16高位/残差拆分、三项乘积顺序和FP32累加延续r45，未引入新的精度方案。
- 512的n=2/4/8分别执行1/2/3次平方，全部走原小tile路径；1024的n=2/4/8同样走原小tile路径；2048的n=2/4/8分别执行1/2/3次TMA GEMM。选择依据是padding后的grid并行度，不依赖种子或数据值。
- size=4,n=3样例继续走原小tile计算A²·A。size=0直接返回，n=0写单位阵，n=1复制或alias时返回；一般奇数指数沿用二进制幂。P向128对齐、输入边缘补零、最终输出边界保护和输入输出完全重叠的处理均延续r45。

### 本轮验证及覆盖边界

- `preflight --check-only --emit` 成功同步schedule v2 helper；完整 `preflight --file ... --problem matrix-power` 的lint通过、rules为空，但编译为 `unavailable: nvcc`。未运行CUDA、H20计时或NCU。
- 标准库索引枚举：8192个输出恰好覆盖一次，TMA的64/128行128B swizzle地址均为双射且plane对齐；九组参数与小/大路径分派核对通过。n=2..1025、2^63、2^64−1共1026个指数的幂次数和ping-pong alias枚举通过。生成pipeline状态模型用4stage、10轮、2个抽象consumer遍历2430个状态通过；该模型检查基础协议，不模拟WGMMA实际异步延迟。
- 纯标准库BF16x3/FP32样例模型通过，最大绝对误差7.152557373046875e-6。尝试九组NumPy精度模型时因缺少NumPy失败，未运行该模型；本轮没有九组新的数值实测。CPU样例、索引模型及历史BF16x3平台观测均不能替代本候选GPU正确性测试。
- 独立C++和通用只读审查未发现高严重度问题；两者同样没有CUDA编译/GPU证据。`harness.sol` 不支持matrix-power，返回参数错误。工作区缺失的SCHEDULE_V2文档由现有 `harness/pipeline.py`、`harness/schedule.py` 和TMA seed fixture补足接口信息，无新的题意歧义。
- 替代解释：额外producer warp、barrier轮询、TMA吞吐或descriptor开销可能抵消发射节省；r45也可能受tensor执行而非搬运发射限制。若2048斜率仍≥420 μs，否定主要瓶颈解释；若总时间≥2772 μs，则未达到相对r45至少10%的目标。需要同候选TMA/WGMMA opcode、kernel分项时间和eligible warp/tensor活跃度来区分。没有调用平台或提交git。

## r57：所有尺寸改用 64×32 tile（m64n32k16），3 stage，INFLIGHT=1（候选，未上 GPU）
- 父代 r49/r55（2980 μs）：2048 斜率约 413 μs/GEMM≈125 TF（暂定峰值 148 TF 的 84%）；1024 约 68 μs（≈95 TF，64%）、512 约 13 μs（≈61 TF），两者仍走 INFLIGHT=0。
- 判断：小尺寸主要损失是 SM 间 tile 数量化（1024：256 tile/78 SM=3.28→最多 4；512：64 tile 只占 64 个 SM）和每 k-tile 排空；2048 每 SM 13.13→14 tile，约 6% 量化损失。
- 改动：WgCfg/wgmmaGemm/wgLoadStage 加 BN 模板参数，新增 wgmma m64n32k16（16 个累加寄存器）；multiplyWg 对全部尺寸用 <1,3,INFLIGHT=1,BN=32>，74752 B shared → 3 CTA/SM，carveout=MaxShared。同步协议与父代 2048 路径相同。
- 风险：2048 L2 读流量约 1.07→1.6 GB/GEMM（≈3.9 TB/s，工作集 32 MB 在 L2 内）。若 2048 变慢而小尺寸变快，下一轮按尺寸分派 BN。
- 数值方案不变。lint ok、rules=[]；nvcc 不可用，未编译。预测总约 2790 μs。

## r58：精度方案 BF16x3 → 2 的幂缩放 FP16 hi + E4M3 交叉项（候选，未上 GPU）
- 依据：父代 2048 约 413 μs/GEMM，已达 3×BF16 暂定峰值的 84%；tile/流水线只剩约 6% 量化空间，要再省 10% 以上只能减少 tensor 工作量。
- 每个矩阵 X 先乘 2^e，使 max|X|·2^e 落在 [128,256)；e 由设备端 max|X| 得出（输入走 maxAbsKernel，中间结果在 GEMM epilogue 里 atomicMax）。hi=fp16_rn，hi8=e4m3(hi)，lo8=e4m3((x−hi)·2^11)。
- 交叉项 hiA·loB+loA·hiB 合成一次 E4M3 GEMM：A 的 x 平面每 64 宽 K 块按 [hi8|lo8] 存放，B^T 的 xT 平面按 [lo8|hi8] 存放，每块 128 B，与 fp16 的 128 B 行使用同一套 128B swizzle 布局和描述符。
- 每个 k-tile 发 4 条 wgmma m64n64k16 f16 和 4 条 m64n64k32 e4m3，累加到两个 FP32 累加器；tensor 时间从 3 个 BF16 单位降到 2 个。tile、stage、INFLIGHT、shared 用量（每 stage 32 KB）与父代相同。
- 非末次 GEMM 写 FP32 tmp 并记录 max，再由 splitScaled 生成四个平面（替代原来 epilogue 里逐元素的转置 store）。mma.sync 回退路径（BF16x3）原样保留。
- 误差：交叉项最坏相对误差约 2^-13·Σ|a||b|，典型约 2^-16。手算 300.1·I 平方：误差约 1.5，容差 9.0。def.py 的分布（0.1I+0.01R）离 atol 有几个数量级的余量。
- 模型 `scratch/mp_fp16_e4m3_model.py` 已写好，但本会话没有执行权限，未运行。lint ok；rule warning 是 shuffle 后的 lane0 atomicMax，属误报。nvcc 不可用，未编译。
- 待人类确认：E4M3 交叉项对极端的对角主导输入最坏情况接近 rtol 1e-4；对 def.py 分布和 300.1·I 都在容差内。
