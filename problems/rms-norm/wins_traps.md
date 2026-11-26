# wins & traps（驱动维护，agent 只读）

## wins
- (81.4 μs) 待复验：保留4096独立线程组分派，并以远端资源与配对耗时判断同步或调度贡献。
- (81.5 μs) 待复验：短行的瓶颈是每行在途量与 CTA 同步延迟，warp-per-row 应保留为 N=1024 的分派。

## traps
- [lose] 待复验：异步 bulk 预取也无法缩小 #2 差距，说明 8192 档已受 HBM 读写混合效率限制，停止该档数据流类改动。
- [无效] 仅对连续 N=8192 行比较 L2 重读、CUTLASS 整行寄存器加载和共享暂存三种数据流，测试 H1 的缩短寄存器生命周期是否改善吞吐；低置信度预期总计节省 0.3 us。 → 所有用例都没变：这个资源不是瓶颈
- [无效] 对 N=8192 档放 3 种写法：冠军寄存器单读、flashinfer 式低寄存器两遍（第二遍从 L2 重读）、持久 CTA 逐行软件流水（读下一行与本行归约/写出重叠），预期最佳写法省 0–1.5 us。 → 所有用例都没变：这个资源不是瓶颈
- [lose] 待复验：回滚 #3，记录共享暂存与寄存器驻留的同次对照，不把静态寄存器降低视为吞吐收益。
- [lose] 待复验：保留冠军，认为本次 vLLM shared 暂存移植的额外流量或并发限制抵消了寄存器收益，不继续微调该结构。
- [lose] 待复验：cache policy 与 launch 参数均已穷尽，本题已到实测下限，建议停止搜索。
- [无效] 按 H1 独立扫描 N=8192/16384 每行 CTA 线程数，在单次加载和 float4 不变时调整每线程寄存器需求与行内并行度，预期 A 轨合计节省 1.10 us。 → 所有用例都没变：这个资源不是瓶颈
- [lose] 待复验：回滚本轮分派参数化，降低 N=8192 行内并行度及寄存器驻留权衡的优先级，不把静态资源变化当成端到端收益。
- [lose] 待复验：回滚该归约，降低同步等待收益假设优先级，结合远程指令与耗时判断重复归约开销或 launch 下限。
- [lose] 待复验：回滚本改动，降低同 CTA 行间读写交错的优先级；结合 Rows=1 对照、寄存器和 spill 判断额外同步、驻留或已有带宽饱和是否抵消收益。
- [lose] 待复验：回滚流式写出，降低 L2 输出保留优先级的收益假设优先级，后续考虑 CTA 内加载/写出重叠。
- [lose] 待复验：回滚四链累加，优先检验带宽或写路径瓶颈，不能凭静态 FMA 链继续认定计算依赖为主因。
- [lose] 待复验：Single-wave residency does not pay for the L2 re-read. Treat the tail as non-limiting and look instead at load/store overlap within a CTA, or at write-path cache hints.
- [lose] 待复验：The tail and occupancy are not limiting; the gap to the floor is per-SM bandwidth or launch overhead, so look at the 1024x1024 launch/overhead path and the load/store overlap inside a CTA instead.
