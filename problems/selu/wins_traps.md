# wins & traps（驱动维护，agent 只读）

## wins
- (392.7 μs) 待复验：保留 CTA 跨步访存，以远程逐形状计时确认收益，不据此宣称已证明内存分区瓶颈。

## traps
- [lose] 待复验：回滚该精度拆分；若正确但仍无收益，将其记录为 FMA 替代 SFU 无净收益的证据，降低继续优化本题的优先级。
- [lose] 待复验：回滚本轮数学简化，若正确但无加速则将剩余差距优先归于实际内存吞吐限制。
- [lose] 待复验：Block scheduling is not the limiter and selu sits at the practical HBM ceiling. Deprioritize this problem.
- [lose] 待复验：Cache hints are neutral; the kernel sits at the practical HBM read+write ceiling, and further rounds on selu have low expected value.
- [lose] 待复验：The 8192x8192 config is already at its knob optimum; the remaining gap needs a structural change (cache eviction hints or a persistent kernel), not tiling.
