# demo_attn milestone

## 0. Problem statement and target
target_ms: 0.30
Total over all cases 0.30 ms [ESTIMATE]; equivalence judge: harness.local check.

## 1. Problem contract (Math Spec)
O = softmax(Q K^T / sqrt(d)) V, bf16 in, fp32 accumulate.

## 2. Decision DAG + phase order
```
M0 (D0.1 -> D0.2) -> M1 (D1.1)
```

## 3. Decision details
### D0.1 CTA tile and warp roles
- Action: one CTA per 128-row Q tile; one producer warpgroup, two consumer warpgroups
- Purpose: keep tensor work fed while loads run ahead
- Trigger condition: foundation, first step
- Cost: smem for K/V stages
- Depends on: —
- Handoff protocol: [SYNC: mbarrier-pipeline] producer fills K/V stages, consumers release them
- Feed form: [GATHER: none] (affine tile loads)
- Consumer phase: [PHASE: none] (single consumer phase in M0)

### D0.2 K/V pipeline depth
- Action: 2-stage K/V ring
- Purpose: overlap the next K/V tile load with the current tile's math
- Trigger condition: after D0.1
- Cost: one more K/V stage of smem
- Depends on: D0.1
- Handoff protocol: [SYNC: mbarrier-pipeline] full/empty per stage
- Feed form: [GATHER: none]
- Consumer phase: [PHASE: none]

### M0 Gate
- End-to-end performance line: ≤0.50 ms [ESTIMATE]
- Mechanism-verification line: tensor pipe active % ≥40% on the largest case
- Mechanism-verification line: stall_barrier share ≤15% of warp cycles [VERIFY: ncu-direct]

### D1.1 Softmax overlap
- Action: issue the next tile's MMA before this tile's softmax
- Purpose: hide softmax under the other group's MMA
- Trigger condition: M0 gate passed and tensor pipe idle during softmax
- Cost: named barriers, register pressure
- Depends on: D0.2
- Handoff protocol: [SYNC: named-barrier] consumer groups hand off the MMA slot
- Feed form: [GATHER: none]
- Consumer phase: [PHASE: none] (ping-pong deferred to a later milestone)

### M1 Gate
- End-to-end performance line: ≤0.30 ms [ESTIMATE]
- Mechanism-verification line: tensor pipe active % ≥60% on the largest case

## 4. Known dead ends
| Decision | Symptom | Trigger iteration | Retry precondition |
|------|------|-----------|----------|

## 5. Global correctness / performance gate
atol=1e-2, rtol=1e-2; every case must pass.

## 6. Rules
One decision row per round; anti-plagiarism clause; INFEASIBLE clause.

## Worked Example
seq=4096, d=128, 2 stages of 32 KiB each.
