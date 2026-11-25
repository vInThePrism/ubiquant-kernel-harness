# wins & traps（驱动维护，agent 只读）

## wins
- (4570.0 μs) 待复验：smem 指令和 wavefront 是 S>1 组的主成本；下一步把同样的块归约用到 S=1 组（K5d2，1200 μs），走 g>1 的标量 fill 路径。

## traps
- [lose] 待复验：smem/barrier 不是 K7/K4 的主瓶颈（或者寄存器压力导致占用率下降）；回到 r53 结构，在有计数器前优先考虑减少 halo 字节和 DRAM 利用率。
