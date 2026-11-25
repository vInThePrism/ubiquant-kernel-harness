# wins & traps（驱动维护，agent 只读）

## wins
- (2270.0 μs) 待复验：2048 原本受 tensor 吞吐限制，FP16+FP8 交叉项方案把这一上限降低约三分之一；下一步可在此基础上合并 64×32 tile（r57）用于小尺寸。

## traps

