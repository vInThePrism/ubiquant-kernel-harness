# wins & traps（驱动维护，agent 只读）

## wins
- (4150.0 μs) 待复验：S=1 的组同样受每平面 smem 指令数支配，向量化 fill/D/W 加寄存器 H 滑窗的模式可以推广到 K2S2d2/K3S3d3（g=3 需要另做 select）。
- (4570.0 μs) 待复验：smem 指令和 wavefront 是 S>1 组的主成本；下一步把同样的块归约用到 S=1 组（K5d2，1200 μs），走 g>1 的标量 fill 路径。

## traps
- [lose] 待复验：寄存器不变时提高在途字节没有用，说明 K7 的约束是 halo/L2 字节或 smem 指令数，而不是延迟；回退到 pool_blk，转向 H3（加宽 TW，减少 W halo）。
- [lose] 待复验：回退该 H 数据流；若 K4 和 K7 均回退则停止无编译资源证据的 H 寄存器归约扩张，若只 K7 回退则优先怀疑历史寄存器压力，不直接归因 barrier。
- [lose] 待复验：smem/barrier 不是 K7/K4 的主瓶颈（或者寄存器压力导致占用率下降）；回到 r53 结构，在有计数器前优先考虑减少 halo 字节和 DRAM 利用率。
