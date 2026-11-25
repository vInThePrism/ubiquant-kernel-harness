# batch_invariant_gqa 笔记

## 已确认的事实
（题面确认后填写。每条注明来源。）

## 参考实现（借鉴须在此记录来源）
- 参考候选：`vendor/forgekernel/kernels/attention/attn_fwd_gqa16/h100/gen2/kernel.py`（ForgeKernel，Apache-2.0；H100 上比 FA4 快 15%）。不含批不变性，需在 M0 补上。`python -m harness.forge distill --problem batch_invariant_gqa`。

## 有效的思路

## 无效的思路（避免重复）

## 待人类确认
- "批不变性"的确切定义（是否要求逐位一致）
