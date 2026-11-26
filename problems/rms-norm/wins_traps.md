# wins & traps（驱动维护，agent 只读）

## wins
- (81.5 μs) 待复验：短行的瓶颈是每行在途量与 CTA 同步延迟，warp-per-row 应保留为 N=1024 的分派。

## traps
- [无效] 按 H1 独立扫描 N=8192/16384 每行 CTA 线程数，在单次加载和 float4 不变时调整每线程寄存器需求与行内并行度，预期 A 轨合计节省 1.10 us。 → 所有用例都没变：这个资源不是瓶颈
- [lose] 待复验：回滚本轮分派参数化，降低 N=8192 行内并行度及寄存器驻留权衡的优先级，不把静态资源变化当成端到端收益。
- [lose] 待复验：回滚该归约，降低同步等待收益假设优先级，结合远程指令与耗时判断重复归约开销或 launch 下限。
- [lose] 待复验：回滚本改动，降低同 CTA 行间读写交错的优先级；结合 Rows=1 对照、寄存器和 spill 判断额外同步、驻留或已有带宽饱和是否抵消收益。
- [lose] 待复验：回滚流式写出，降低 L2 输出保留优先级的收益假设优先级，后续考虑 CTA 内加载/写出重叠。
- [lose] 待复验：回滚四链累加，优先检验带宽或写路径瓶颈，不能凭静态 FMA 链继续认定计算依赖为主因。
- [lose] 待复验：Single-wave residency does not pay for the L2 re-read. Treat the tail as non-limiting and look instead at load/store overlap within a CTA, or at write-path cache hints.
- [lose] 待复验：The tail and occupancy are not limiting; the gap to the floor is per-SM bandwidth or launch overhead, so look at the 1024x1024 launch/overhead path and the load/store overlap inside a CTA instead.
