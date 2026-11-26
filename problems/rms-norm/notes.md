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
