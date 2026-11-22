# 待确认问题

会影响实现的未知项。确认后在此打勾并写明答案/来源，再更新相关文档。

## 报名 / 行政（最紧）

- [ ] 队伍：是否组队？队长是谁（评测用队长的 GitHub 账号）？
- [ ] 所有队员已各自提交报名表（11/27 18:00 北京时间截止，审核最多 2 个工作日）
- [ ] 拿到模拟赛题入口

## 拿到模拟题后第一件事：验证"平台基于 Tensara"（决定 L0 底座）

- [x] 编辑器生成的起始代码与 Tensara `starter.ts` 一致（练习赛 GELU 已确认）（CUDA：`extern "C" void solution(...)` 设备指针 + 尺寸参数；CuTe：`@cute.jit def solution(...: cute.Tensor, ...)`）
- [ ] 提交一个只含 `std::sort` 的解，报错文字是否为 "Forbidden usage detected: matched forbidden pattern ..."
- [ ] Triton 解在注释里写 `torch.`，是否报 "You cannot use PyTorch in the code!"
- [x] Run 只跑 sample，但显示 stdout（含 device printf）；Submit 详情页给出各用例耗时
（以上用 Run 即可，不计成绩。若不一致 → L0 改以 SOL-ExecBench 为底座，见 ARCHITECTURE §3 L0）

## 看到模拟题后立刻填（每题 `problems/<id>/def.py`）

- [ ] 入口签名、语言选项、dtype、shape 集合、性能用例数 n、精度 atol/rtol
- [ ] 题面里的**实现约束**（融合方式、禁用项）——这些不能被数值通过豁免
- [ ] 标程时间是否可见？（排行榜/Run 输出里有没有各用例耗时）
- [ ] 正式赛题是否与模拟题相同？（FAQ 只说界面一致，没说题目相同）
- [ ] "清零/间隙/分配是否计入计时"的确切口径
- [ ] Batch-invariant GQA 的"批不变性"确切定义（决定 check 是否需要逐位一致检查）

## 需要问主办方（hackathon@ubiquant.com）

- [ ] 正式赛计分：练习赛页面写的是"base × min(1.5, T_std / 总 GPU 时间)"（总时间之比），赛制文档写的是逐用例比值之和。正式赛用哪个？
- [ ] 在 Run 的 solution() 里自行分配真实尺寸缓冲区、计时并 printf（用作性能测量）是否允许？

- [ ] 用浏览器自动化点击 Run/Submit 是否允许？（FAQ 只说"仅支持页面提交"。练习赛可用；正式赛在得到答复前，Submit 由人点击）
- [ ] 平台 Run 的输出里能否看到各用例耗时/误差

## 环境

- [x] ncu 可用（用户确认：自有租卡有权限）。v2 改用 bwrap 沙箱，agent 与人同一用户，权限一致；待实测 bwrap 内 ncu 正常
- [ ] 租卡上能否安装 `bubblewrap`（容器环境可能不允许创建 user namespace；不行则退回"独立用户"方案）
- [ ] 租哪种 Hopper 机？（H100/H200/H20；是否有 root 以锁频）
- [ ] 本地 Triton / PyTorch / CUDA 版本，尽量对齐平台镜像（cutlass-dsl 固定 4.3.5；其余未公布）
- [ ] Claude Code 与 Codex CLI 的订阅额度窗口实际能撑多少轮迭代

## 设计待定

- [ ] 接受门槛：固定百分比 vs 噪声自适应（P1 实测噪声后定）
- [ ] 是否在 v0 就加独立审稿会话（见 ARCHITECTURE §8）

## 平台校准与验收

- [ ] 平台 nvcc 的目标、优化选项与具体镜像是什么？分别记录 sm_90 / sm_90a 的合法最小实现编译结果。
- [ ] 该 H20 SKU 各精度的官方稠密峰值、时钟和统计口径是什么？暂定值不用于剪枝。
- [ ] 提交详情页是否完整保留源码文本，能否可靠关联本次点击和新的 submission ID？用正常练习题核对首次、重复、排队、超时、切换语言的情况。
- [ ] 平台计时里随机输入准备、清零和调用间隔的边界与本地 CUDA event 有何差异？用相同源码和逐 shape 数据校准。
