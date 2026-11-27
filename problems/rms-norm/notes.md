# rms-norm notes

## r2 cluster row-split (agent)
- H0: rows N>=4096 split over a thread-block cluster (C via @sweep), DSMEM partial-sum exchange, 256 thr/CTA.
- Why: the 16384 kernel had 78 regs → 3 CTA/SM; 512 rows = 2.19 waves → big tail. C=4 → ~30 regs, 8 CTA/SM.
- Sync: arrive.release/wait.acquire to publish partials; second arrive after the remote read, wait at kernel end (exit guard).
- Could not compile locally (no nvcc on Mac); lint + preflight check-only are clean.
- Predicted total 73 μs (16384 ~19, 8192 ~37, 4096 ~11.5, 1024 5.9).

## r3 two-pass single-wave (agent)
- H0: the r2 cluster split never reached one wave (C=4 → 3.28 waves). Wave math: 16384 has 2.19 waves → 73% efficiency (measured 71%); 4096 has 1.64 → 82% (measured 67%).
- Change: N=16384 (256 thr, minBlocks 8) and N=4096 (128 thr, minBlocks 16) use a two-pass kernel: pass 1 accumulates only, pass 2 re-reads (L1/L2) in reverse and writes. All rows stay resident in one wave.
- Sweep: kTwoPassBatch{4096,16384} ∈ {2,4,8}. Unchanged: 8192 (input 64 MB > L2, so a two-pass re-read would miss) and 1024.
- Predicted: 16384 ~19.5, 4096 ~10.8, total ~77.5 μs. No nvcc locally; lint and preflight check-only are clean.

## r4 warp-per-row for N=1024 (agent)
- Evidence: r3's local A-track run lost on 4096 (11.9 vs 11.0) and on 16384 (28.9 vs 25.5), so two-pass hurts. The 1024 case is only 36% of floor.
- Change: N=1024 now uses one warp per row (8 float4 per lane, xor-shuffle reduction, no __syncthreads), kWarpRowWarps @sweep 2,8,4. Grid is single-wave.
- Other dispatches are unchanged. screen_case_index 0. Predicted 5.87→~4.6 μs, total ~81.4.

## Current round: four-chain sum for N=16384
- H0 (insights.md absent): replace the 64-FMA dependency chain with four 16-FMA component sums and a balanced merge, only for N=16384.
- Retain the single-load register-resident algorithm, float4 accesses, reduction, epsilon and launches; no tunable constants changed.
- Parent evidence: 78 registers, no spill; load/compute dependency is a hypothesis, with bandwidth/occupancy as alternatives.
- Predict cases [5.87,12.45,40.88,21.80] μs, total 81.0 μs; screen_case_index=3.
- Risk: three more accumulators could raise register pressure; FP32 regrouping needs remote correctness verification.
- lint clean and preflight --check-only checked (rules=[]); no local compilation/GPU measurement.

## Current round: streaming output for N=8192
- H0 (insights.md absent): use st.global.cs.v4.f32 only in the N=8192 dispatch; retain register-resident input and all arithmetic/launches.
- Evidence: 64 MiB input exceeds 60 MiB L2, plus 64 MiB output; parent has vector stores, 46 registers and no spill. L2 contention remains a hypothesis.
- cs assigns evict-first priority to output; it does not reduce required HBM traffic. HBM bandwidth or CTA instruction scheduling may instead dominate.
- Predict cases [5.87,12.45,39.50,23.38] μs, total 81.20 μs; screen_case_index=2.
- Reject if case 2 does not improve or cache policy harms total time; remote SASS must confirm the store policy actually changed.
- Reference semantics, epsilon, reduction order, float4 alignment and all test/sample dispatches unchanged.
- lint clean; preflight --check-only checked, rules=[]; no local compilation or GPU measurement.

## Current round: inter-row load/store overlap for N=8192
- H0 (insights.md absent): interleave next-row float4 loads with current-row stores inside a CTA, reusing each register slot after its store.
- Only N=8192 changes; kOverlapRows @sweep 1,2,4 (current 2), screen_case_index=2.
- One load/store per element, original serial FMA order, epsilon 1e-5 and FP32 retained; other dispatches and sample (4,4) unchanged.
- CTA-uniform partial row groups handle arbitrary B; each group has one final output stage, with an extra barrier protecting shared reduction reuse.
- PTX volatile load/store pairs request overlap without two full register buffers; native scheduling and register count need remote verification.
- Predict cases [5.87,12.45,39.10,23.38] μs, total 80.80 μs; reject if Rows=2/4 fail to beat Rows=1 or the parent.
- Alternatives: existing CTA concurrency already saturates HBM; fewer CTAs, extra barriers or register overhead may erase gains.
- lint clean; preflight --check-only checked, rules=[]; no CUDA compilation, correctness test or GPU timing on this Mac.

## Current round: one-barrier reduction for N=1024
- H0: insights.md absent; retain 256-thread row layout and replicate the final eight-warp sum using XOR shuffles in every warp.
- First barrier publishes eight partial sums; each lane reads slot lane&7, then XOR 4/2/1 gives every lane the row sum, removing the second barrier/shared scalar write.
- Only N=1024 changes; no launch/tile constants changed, no sweep; screen_case_index=0.
- Evidence: parent case 0 has one float4/thread, 17 registers and no spill; synchronization bottleneck remains a hypothesis without counters.
- Predict cases [5.30,12.45,40.88,23.38] μs, total 82.01 μs. Compare against same-run A-track parent, not mixed-track timings.
- Reject if case 0 is not faster or SASS retains both barriers; alternatives are launch/traffic dominance and duplicated reduction instruction cost.
- FP32, epsilon 1e-5, per-row semantics and all test/sample coverage retained; addition grouping requires remote tolerance verification.
- lint ok, violations=[]; preflight --check-only checked, rules=[]; no CUDA compilation or GPU validation locally.

## Current round: H1 row parallelism scan for N=8192
- Only case 2 changes: kThreads8192 @sweep 128,256,512 (current 256); screen_case_index=2.
- Parameterize vector stride, register array length and reduction warp count together; keep one CTA/row, single input load, float4, FP32 and two barriers.
- Parent: 46 registers, zero spill; residency/latency bottleneck is a hypothesis without counters, with HBM service time as an alternative.
- Predict cases [5.87,12.45,40.30,23.38] μs, total 82.00 μs; allow no gain versus 82.58 μs.
- Reject if 128/512 do not stably beat same-run 256/parent; inspect each variant's registers/spill and vector accesses remotely.
- All scan points cover complete float4 tiles and full warps; other specializations and generic sample (4,4) retain parent behavior.
- Epsilon 1e-5 and reference semantics retained; changed FP32 sum grouping needs remote tolerance validation (rtol=2e-4, atol=1e-4).
- lint clean; preflight --check-only checked, rules=[]; no CUDA compilation or GPU validation on this Mac.

## Current round: H2 independent row groups for short rows
- N=1024/4096 use 32*W / 64*W threads per row, R independent rows per CTA.
- W @sweep 1,2,4 and R @sweep 1,3,4,2: 12 combinations, maximum 1024 threads.
- Keep single float4 input load and register residency; one-warp rows need no barrier, other rows one publication barrier.
- Invalid tail rows participate in synchronization without memory access; generic sample and long rows retain parent paths.
- H2 extended using supplied quack 32/64 threads-per-row configuration to target >=1 us combined benefit.
- Predict A-track cases [6.78,10.41,44.58,25.30] us, total 87.07 vs supplied 88.22; no screen_case_index.
- Register pressure, fewer schedulable CTAs and launch overhead may erase the hypothesized synchronization benefit.
- FP32, epsilon 1e-5 and complete vector coverage retained; changed reduction grouping requires remote tolerance check.
- lint clean; preflight --check-only checked with rules=[]; GPU compilation/correctness/timing deferred to driver.

## Current round: H1 independent long-row parallelism sweep
- Only N=8192/16384 change; independently sweep threads/row 128,256,512,1024 (16 combinations, current 256/256).
- One CTA/row, register-resident single input load, float4, FP32, serial per-thread FMA chain and two barriers retained.
- Template thread count controls vector stride, register array size and reduction warp count together; no row grouping.
- Extended H1 with 1024 threads to test lower per-thread storage; all points divide vector counts and use full warps.
- Parent long-row registers are 46/78 with no spill; residency/latency benefit remains a hypothesis without counters.
- Predict A-track [7.33,11.01,43.98,24.80] us, total 87.12 vs 88.22; no screen_case_index because two dispatches change.
- Predicted 1.10 us gain is uncertain near the measured copy floor; zero gain is plausible.
- Reject unless some sweep pair stably beats same-run parent; inspect registers, spills and vector width per specialization remotely.
- Epsilon 1e-5 and per-row semantics retained; changed reduction grouping requires remote rtol=2e-4, atol=1e-4 validation.
- Short rows and generic sample (4,4) retain parent behavior; maximum shared reduction storage is 32 floats.
- lint passed with violations=[]; preflight --check-only passed with rules=[]; no local compilation or GPU measurements.

## Current round: H2 retry (r1 lost to platform timeout), row groups for N=1024/4096
- New rms_norm_group_kernel<N,TPR,ROWS>: TPR threads per row, ROWS rows per CTA; long rows/generic unchanged.
- TPR=32: xor-butterfly only, zero barriers/smem; TPR>32: one barrier, each thread sums its group's warp partials.
- Sweep kTpr1024 32,64,128 x kRows1024 4,8 x kTpr4096 128,256 x kRows4096 1,2 = 24 combos (parent-like 256/1 for 4096 included).
- Invalid tail rows skip memory but join the barrier; return only after it.
- Predict A-track #0 -0.5, #1 -0.2 us; total ~87.5 vs 88.2. Zero gain plausible (launch/traffic floor).
- lint ok, preflight rules=[]; no local GPU.

## Current round: H2 shared short-row mapping sweep
- N=1024/4096 use 32*factor / 64*factor threads per row, independent rows per CTA.
- factor @sweep 1,2,4 and rows @sweep 1,2,3,4: 12 combinations, maximum 1024 threads.
- Register-resident float4 single load; warp butterfly; multi-warp rows use one publication barrier.
- Invalid tail rows join synchronization but skip input/output; long rows and generic path unchanged.
- H1 already tied; H2 retry extends short-row benefit using supplied quack 32/64 mapping.
- Predict A-track #0 -0.60, #1 -0.45 us; total 87.17 vs 88.22 us; no single-case screen.
- Zero gain remains plausible; reject absent stable same-run total improvement and inspect spill/BAR remotely.
- FP32 row mean, epsilon 1e-5 retained; changed sum order requires remote tolerance validation.
- lint clean; preflight checked with rules=[]; no local CUDA compilation or GPU timing.

## Current round: N=1024 warp-per-row (zero barrier) + N=4096 threads sweep
- N=1024: one warp per row, 8 float4/lane register-resident, xor butterfly, no smem/barrier; kWarpsPerCta1024 @sweep 1,2,4,8.
- N=4096: rms_norm_row_kernel<4096,THREADS>, kThreads4096 @sweep 128,256,512,1024 (256 = parent); 16 combos.
- N=8192/16384/generic unchanged (block_sum now templated on THREADS=256, same codegen expected).
- Basis: r5 showed #0 -0.64 us with 32-thread/1-row mapping; #1 independent-row mapping gave nothing, so only thread count swept.
- Predict #0 -0.6, #1 -0.1, total ~87.5 A-track. Gain may fall below 0.53 us gate; lint clean, no local GPU.

## 待人类确认：本轮收益门槛与剩余空间冲突
- 本轮要求只实现预期节省至少 1.0 us 的改动，但所附逐例剩余空间合计仅 0.85 us。
- insights H1 已在 r3 扫描持平；H2 已由 r6 保留，case 0 只剩约 0.06 us。
- case 1 剩余约 0.78 us；现有记录不支持其单独提供至少 1.0 us 收益。
- 没有足够证据提出符合门槛的新结构；不重复已失败扫描，不修改冠军解，不虚报预测。
- 待确认：允许低于 1.0 us 的结构探索，还是结束本题搜索；本轮依歧义规则退出。

## Current round: N=4096 persistent grid + next-row register prefetch
- rms_norm_persistent_kernel<4096,T>: grid=min(B, SMs*kCtasPerSm4096), grid-stride rows, loads of row+stride issued before reduce/store of row.
- warp_sums double-buffered by parity (no extra barrier). kCtasPerSm4096=0 keeps parent path as in-sweep control.
- Sweep kThreads4096 128,256,512 x kCtasPerSm4096 0,2,4,8 = 12 combos. Other N unchanged.
- Predict #1 -0.3 us (below 1.0 us ask; remaining room is only 0.78 us). lint/preflight clean.

## 待人类确认：本轮仍无满足收益门槛的证据
- 本轮要求预期收益至少 1.0 us，但所附剩余空间合计仅约 0.85 us。
- H1 已扫描持平；H2 已实现，r9 预取目标例仅快约 0.06 us，不支持微秒级收益预测。
- 按歧义规则保留 solution.cu，不重复实验、不新增参数、不虚报预测。
- 待确认：降低结构探索的预期收益门槛，或结束本题搜索。

## Current round: global cache-policy sweep on all specialized paths
- load_vec/store_vec helpers; kLoadPolicy @sweep 1,2,0 (cs / nc.L1::no_allocate / default), kStorePolicy @sweep 1,0.
- Re-sweep kWarpsPerCta1024 2,1 and kThreads4096 256,128 -> 24 combos; (0,0,1,128) = exact parent control.
- Applies to N=1024/4096/8192/16384 kernels; generic unchanged. Math order unchanged -> bitwise-identical numerics.
- r2 only tested .cs store on 8192 (tie); load-side policy and #1 never tested. Sweep is near-free.
- Predict #1 -0.2 us, likely tie overall; if loss, conclude problem is at measured floor and stop. lint/preflight clean.

## Current round: vLLM transplant with shared row retention
- Source: vllm-project/vllm 5b5b371e32 layernorm_kernels.cu; Apache-2.0 attribution retained.
- N=4096/8192/16384: grid=B, one CTA per row, vector reduction then normalized write.
- Preserve two traversals; stage full row in shared memory to avoid the reference's second global read.
- Threads @sweep 128,256,512; vector width @sweep 1,2,4; defaults 256/4 match reference.
- First barrier publishes row and warp sums; second publishes thread0's scale. No async protocol.
- N=16384 opts in to 64 KiB dynamic shared memory; capacity/extra shared traffic may regress.
- N=1024 retains warp kernel; unaligned pointers and non-multiple-of-four tails use scalar fallback.
- Predict same-run A total 86.1 us, deltas #0 0/#1 -0.1/#2 -0.6/#3 -0.4; low-confidence structural estimate.
- lint violations=[]; preflight checked, rules=[]; CUDA compilation/correctness/timing left to remote driver.

## 待人类确认：本轮结构探索收益门槛
- 本轮仅允许预期节省至少 1.0 us；所附同流量实测下限合计仅余约 0.85 us。
- H1 的 TMA 双缓冲尚未被直接证伪，但 r9 寄存器预取持平、r12 shared 暂存变慢，不能据此诚实预测至少 1.0 us 收益。
- H2 已有平台 cache-policy 反例，H3 预期仅 0.2–0.5 us，均不满足门槛。
- 保留冠军 solution.cu；待确认是否允许低于 1.0 us 的 H1 结构探索，或结束本题搜索。

## 待人类确认：本轮未找到满足收益门槛的候选
- 要求预期节省至少 1.0 us，而所附同流量实测剩余空间合计约 0.85 us。
- H1 TMA 双缓冲尚未直接验证；r9 寄存器预取持平、r12 shared 暂存变慢，不足以支持至少 1.0 us 的诚实预测。
- H2 有平台回退证据；H3 预期仅 0.2–0.5 us，均不满足本轮门槛。
- 保留冠军代码，不新增扫描参数；待确认降低结构探索门槛或结束本题搜索。

## 待人类确认：第 15 轮 insights 与收益门槛冲突
- H1 预期仅 0–0.5 us，H2 合计仅 0–0.5 us；均不支持本轮要求的 ≥1.0 us 预测。
- copy 时间只作先验，不据此断言硬下限；目前没有支持更大收益的新同次测量或硬件证据。
- 保留冠军 solution.cu，不重复原样性能实验；待确认降低探索门槛或结束搜索。
- lint 通过，violations=[]；preflight checked，rules=[]。

## 待人类确认：本轮 ≥1.0 us 门槛仍无证据支持
- 最新 insights H1/H2 各仅支持 0–0.5 us 探索收益，H3 直接收益为零。
- copy 时间仅为先验；没有新同次测量或计数器支持 ≥1.0 us 结构收益。
- 按歧义退出规则保留冠军，不生成原样性能候选，不虚报收益。
- 待确认：允许低于 1.0 us 的 H1 结构探索，或结束本题搜索。
 
## 待人类确认：本轮候选选择受收益门槛阻塞
- H1 的 -1 至 +4 us 是低置信度变化范围，不能把最乐观端点当作期望收益。
- H2 预计节省 0–0.5 us；H3 需要本轮禁止使用的远程诊断工具。
- 无新增证据支持预期节省 ≥1.0 us；不修改冠军解，不生成原样性能候选。
- 待确认：降低探索收益门槛，或结束本题搜索；拷贝时间不作为不可突破的硬下限。
- 本轮 lint violations=[]；preflight checked，rules=[]；未编译或计时。

## 待人类确认：本轮探索收益与强制门槛不匹配
- H1 分组归约预计仅节省 0–0.5 us；H2 同量级，H3 无直接收益。
- 无新增同次测量或硬件证据支持 ≥1.0 us；保留冠军，不生成原样候选。
- 待确认：允许低于 1.0 us 的 H1 探索，或结束搜索。
- lint violations=[]；preflight checked，rules=[]；未调用平台。

## 待人类确认：本轮收益门槛仍与证据不匹配
- H1/H2 各仅支持 0–0.5 us 探索收益；没有新证据支持至少 1.0 us。
- #1 当前为 128 线程单行 CTA；分组多行可能减少同步，但收益尚未验证。
- copy 下限仅作先验，不据此证明不存在更快结构。
- 保留冠军代码，不重复原样性能实验；报告预测改善为零。
- 待确认：降低探索收益门槛，或结束本题搜索。

## 待人类确认：第 20 轮 H1 与收益门槛冲突
- 最新 H1 变化范围为 -1 至 +4 us 且收益置信度低，不能据其最乐观端点宣称预期节省至少 1.0 us。
- H2 预期节省 0–0.5 us；H3 所需计数器工具本轮不可用。
- 保留冠军 solution.cu；不把无 spill 或拷贝时间单独当作结构已最优的证据。
- 待确认：允许低于 1.0 us 的 H1 结构探索，或结束本题搜索。

## 待人类确认：本轮结构探索门槛未获证据支持
- H1 的 -1 至 +4 us 为低置信度变化范围，不支持期望节省 ≥1.0 us。
- H2 期望仅节省 0–0.5 us；H3 为诊断，没有直接收益。
- 未出现新的同次资源或计时证据；保留冠军解，不生成原样性能候选。
- 待确认：降低结构探索收益门槛，或结束本题搜索。
- lint violations=[]；preflight checked，rules=[]；未编译或计时。
## 待人类确认：当前轮收益门槛冲突
- H1 的 -1 至 +4 us 为低置信度变化范围，不能据其端点推导期望节省 ≥1.0 us。
- H2 预计仅省 0–0.5 us；H3 是诊断，本轮没有新增计数器证据。
- 按歧义退出规则保留冠军，未实施候选；不应将本轮当作结构性能反例或原样候选送测。
- 待确认降低探索门槛或结束搜索；未将同流量拷贝时间视为硬下限。
- lint violations=[]；preflight status=checked、rules=[]；未编译、计时或调用平台。

## 本轮 H1：仅 N=16384 分段共享暂存
- 保留 #0/#1/#2；#3 全局 float4 单读单写，64 KiB 动态共享暂存后输出。
- 扫描线程64/128/256/512与每段1/2/4/8个float4，共16组；全部整除行宽。
- block_sum 的 CTA barrier 发布暂存及归约结果，无异步协议、无缓冲覆盖。
- 预计 A 轨87.2→86.8 us（#3 -0.4 us），低置信度；共享容量与额外读写可能导致回退。
- lint 无 error；preflight --check-only checked、rules=[]；远端负责实际编译、正确性和计时。

## 换写法轮：N=8192 三变体（screen #2）
- 0=冠军寄存器单读；1=flashinfer 式两遍 L2 重读（线程 128–1024）；2=持久 CTA 双行寄存器预取（线程 256/512，每 SM 2/4/8 CTA）。
- 变体 2 warp_sums 奇偶双缓冲，每线程自行累加各 warp 部分和，单次 barrier/行。
- 其他分派不变；lint violations=[]；预测 #2 -0.5 us，低置信度。

## 换写法轮：N=8192 CTA 数据驻留对照
- 0=库 r510000_v1 flashinfer 两遍；1=CUTLASS 整行寄存器加载/XOR CTA归约；2=CUTLASS归约+QuACK/H1共享暂存重读。
- 仅改 N=8192；原短行、16384、通用兜底保留；FP32平方和、mean后加1e-5、float4归一化输出。
- variant/threads/unroll 各3值，共27组合交驱动；寄存器数组循环全展开，避免动态数组寻址。
- 共享版32 KiB，归约barrier发布暂存和归约结果，无异步协议或buffer覆盖。
- 预计同次A轨87.2→86.9 us，仅#2 -0.3 us，低置信度；16384已有回退，不能预设8192获益。
- lint violations=[]；preflight --check-only checked、rules=[]；编译、数值和计时待远端。

## 换写法轮：N=8192 TMA bulk 异步环（screen #2）
- 0=冠军寄存器单读；1=持久 CTA + cp.async.bulk 整行预取环（2/3/4 级）+ 寄存器写出；2=同 1 + 原地缩放后 bulk store。
- 每 SM CTA 数 1/2/4，按 occupancy 截断，避免持久调度失衡。
- 变体 2 覆盖 buffer 前 wait_group.read 1；退出前 wait_group 0。warp_sums 奇偶双缓冲。
- 其他分派不变；lint violations=[]，preflight rules=[]；预测 #2 -0.3 us，低置信度。

## 本轮 H2：4096 独立线程组多行 CTA
- 仅改#1；每行32/64/128线程，每CTA 1/2/4/8行，12组合交H20扫描。
- 寄存器float4单读单写；多warp组一次barrier发布部分和，各warp自行重算行总和；单warp组无barrier。
- 所有尾行线程参与同步，仅有效行访问全局内存；共享存储不复用。
- 预计A轨87.2→86.9 us，#1 -0.3 us，低置信度；寄存器增长可能回退。
- lint violations=[]；preflight --check-only checked、rules=[]；远端负责实际编译、正确性及计时。

## 本轮：N=16384 cluster 拆行（screen #3）
- 新 rms_norm_cluster_kernel：__cluster_dims__(CLUSTER)，每 CTA N/CLUSTER 列寄存器单读，DSMEM 交换 warp 部分和。
- 同步：cluster arrive/wait 发布部分和；读完远端后 arrive，写出后 wait 再退出（保护 smem 生命周期）。
- 扫 kCluster16384 1/2/4/8 x kThreads16384 128/256/512（12 组合）；删除未用 kThreads4096。
- 预测 #3 -0.8 us，低置信度；lint/preflight 无 error。

## 本轮换写法：N=16384 两阶段拆行（screen #3）
- 0=冠军整行寄存器单读；1=两kernel连续列拆行；2=1加输出阶段共享暂存提前加载。
- 所有参考均已移植，本轮采用新结构；不重复r32的cluster/DSMEM协议。
- 扫variant 0/1/2、split 4/8/16、threads 128/256/512，共27组合；变体0保留固定冠军配置。
- 部分和临时缓冲只复用分配，每次调用全部重算；同流kernel顺序发布数据。
- 变体2 barrier发布共享输入，无异步拷贝、无buffer覆盖。
- FP32平方和、除N后加1e-5、rsqrt缩放；其他行宽及通用兜底不变。
- 预计A轨总计87.1→86.9 us，仅#3 -0.2 us；新增启动和输入重读可能回退。
- lint violations=[]；preflight --check-only checked、rules=[]；编译、正确性和计时交远端。

## 换写法轮：N=16384 读写重叠 / 访问提示（screen #3）
- 0=冠军整行寄存器单读；1=持久 CTA（每 SM 2/3/4，occupancy 截断）+ 下一行寄存器预取双缓冲；2=冠军 + ld.nc.L1::no_allocate.L2::256B 读 + kStoreHint(st.cs)。
- 动机：512 CTA 单波全驻留，全局先只读后只写；持久版让读写交错。
- 变体 1 warp_sums 奇偶双缓冲，单 barrier/行，每 warp 自行归约部分和。
- 删除未用 kThreads4096；sweep kVariant×kThreads16384(256/512/1024)×kPersistCtasPerSm×kStoreHint。
- 预测 #3 -0.2 us，低置信度；lint violations=[]，preflight rules=[]。

## 本轮换写法：16384 OneFlow共享缓存（screen #3）
- 0=冠军原样；1=新移植OneFlow RmsNormBlockSMemImpl；2=其主体加vLLM式打包共享重读及现有线程组复制归约。
- 只读参考269-394行；解文件头保留Apache-2.0许可文本及来源，移除框架load/store与inv_rms输出。
- 扫variant 0/1/2、threads 128/256/512、pack 1/2/4，共27组合；冠军不受新增配置影响。
- 全局单读单写，64 KiB动态共享显式opt-in；同步发布输入及部分和，无异步协议、无buffer覆盖。
- #0/#1/#2及通用兜底保持；FP32平方和/N后加1e-5、rsqrt缩放。
- 预测官方总计81.4→81.2 us，仅#3 -0.2 us，低置信度；共享容量和额外读写可能回退。
- lint violations=[]；preflight checked、rules=[]；实际编译、正确性、计时由远端完成。

## 本轮：短行子 warp 行组 + 访问提示（全套，无 screen）
- N=1024 warp_row 泛化为 LANES=8/16/32 lane 每行，一 warp 4/2/1 行；越界行留在 warp 内参与 full-mask shuffle，不访存。
- 新增 load4/store4：kLoadHint=1 用 ld.global.nc.L1::no_allocate.L2::256B，kStoreHint=1 用 st.global.cs；只用于 1024/4096 kernel。
- 删除未使用的 kThreads4096。扫 lanes×warps(1,2)×load×store=24 组合；默认值与冠军等价。
- 预测 #0 -0.2、#1 -0.1 μs，低置信度；lint/preflight 无 error。

## 孵化轮1：16384部分共享缓存
- 保持OneFlow打包共享缓存与复制归约，仅将行首1/1、1/2、1/4暂存共享，其余寄存器保留。
- 动态共享64/32/16 KiB；输入全局单读，输出单写；原barrier发布缓存及部分和，无异步协议。
- 扫threads=128/256/512、pack=1/2/4、cacheParts=1/2/4，共27组合；其他分派不变。
- 假设64 KiB限制驻留；额外寄存器可能抵消收益。预计#3相对挑战者29.22降0.8 us，低置信度。
- 官方口径估计总84.5 us；screen_case_index留空，按孵化轮要求全套比较。
- lint violations=[]；preflight checked、rules=[]；编译、正确性及性能待远端H20。

## 孵化轮2：16384三段缓存（共享+寄存器+L2重读）
- 诊断：256线程48寄存器→寄存器限每SM 5 CTA，512 CTA=1.31波；单波需≥7 CTA/SM，整行64KB放不下。
- 每线程16个float4迭代拆为S个共享、R个寄存器、其余在缩放后从全局重读（本CTA刚读过，应命中L2）。
- __launch_bounds__(256, MINB)压寄存器；变体(S,R,MINB)：0=8,8,1(上轮最好)；1=9,7,6；2=7,4,7；3=6,4,8；4=4,4,8；5=8,4,6；6=5,3,8；7=7,3,7。
- kRereadCs 0/1：重读用__ldg或__ldcs；共16组合。删除旧非combined/pack路径与未用kThreads4096。
- 单barrier发布部分和，无异步协议；lint/preflight无error。预测#3 -0.5 μs（低置信度，L2重读或溢出可能抵消）。
