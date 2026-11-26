# wins & traps（驱动维护，agent 只读）

## wins
- (390.1 μs) 待复验：保留各分派选出的最优实例，说明 #0/#1 的剩余差距有一部分来自指令延迟或 CTA 粒度
- (390.4 μs) 待复验：输出窗口是有害的，冠军改为普通启动 + 流式写；后续再考虑 TMA bulk store（H2）。
- (392.7 μs) 待复验：保留 CTA 跨步访存，以远程逐形状计时确认收益，不据此宣称已证明内存分区瓶颈。

## traps
- [lose] 待复验：回滚小问题分派，停止无计数器新证据的#0静态CTA分组与整波条带方向，不推断已达HBM极限。
- [lose] 待复验：#0 剩下的约 2 μs 差距不来自 CTA 粒度、数学/写回路径或旋转顺序，更可能是启动延迟或 DRAM 读写切换，停止在 #0 上换写法。
- [lose] 待复验：回滚本轮分组实现，停止重复此数据流及参数扩展，不据此断言已达HBM极限。
- [lose] 待复验：回滚最大例映射，记录同步持久CTA未改善吞吐，不能据此否定TMA bulk写回或宣称已达硬件极限。
- [lose] 待复验：回滚移植路径，记录一行一CTA参考结构及缓存组合在本题无稳定净收益，不据此宣称已达HBM极限。
- [lose] 待复验：窗口与写回 cache 策略均无净收益，selu 的访存提示方向彻底穷尽，降低本题优先级。
- [lose] 待复验：读请求粒度不是瓶颈，selu 访存层面提示已穷尽，降低本题优先级。
- [lose] 待复验：回滚旋转参数，不再凭该次 r2 逐形状观测重复旋转扫描，也不推断已达 HBM 极限。
- [lose] 待复验：数学路径和旋转区都已不是瓶颈，selu 已到可实现的极限，停止投入。
- [lose] 待复验：回滚并停止无新计数器证据的 CTA 分组数据流分支，不能由持平推导已达到 HBM 极限。
- [lose] 待复验：保留原 256 线程配置，将该扫描记录为无收益，降低本题继续微调的优先级。
- [lose] 待复验：回滚该精度拆分；若正确但仍无收益，将其记录为 FMA 替代 SFU 无净收益的证据，降低继续优化本题的优先级。
- [lose] 待复验：回滚本轮数学简化，若正确但无加速则将剩余差距优先归于实际内存吞吐限制。
- [lose] 待复验：Block scheduling is not the limiter and selu sits at the practical HBM ceiling. Deprioritize this problem.
- [lose] 待复验：Cache hints are neutral; the kernel sits at the practical HBM read+write ceiling, and further rounds on selu have low expected value.
- [lose] 待复验：The 8192x8192 config is already at its knob optimum; the remaining gap needs a structural change (cache eviction hints or a persistent kernel), not tiling.
