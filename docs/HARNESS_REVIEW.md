# 比赛前交叉评审

评审基线为 main 的 b6d1198。以下“离线通过”指测试用例或替身驱动，尚无本次改动在 H20 上的耗时或分数。

| 目标 | 代码里观察到的问题 | 当前处置与边界 |
|---|---|---|
| 本地正确性 | 原 checker 固定 seed，再调用时保留第一次的正确输出。bench 对所有输入原地 uniform_，会破坏路由索引等整数约束。 | 每次检查选随机种子并记录，重复调用前重新填充输出，检查参考输出数；每次计时由题目生成合法参数。GEMM 仍执行 allclose 和零数检查。其他四类语义须按正式题面实现。CuTe 后续已接入本地评测；见 README 的 A 轨入口。 |
| 公平计时 | 原计时漏了清零；编译器无条件使用 fast math，缓存不区分工具链。 | CUDA events 覆盖清零与 solution，输入分配在区间外。编译缓存包含源码、参数和 nvcc 版本，原子替换。默认本地 sm_90a，可用 HARNESS_CUDA_ARCH 指定。主机开销、设备时钟、缓存冷热与服务端的差异须实测。 |
| 双轨与噪声 | 平台 ACCEPTED 在驱动一律 invalid。混合模式同时把本地时间当 H20 成绩、拿 H20 成绩筛本地。首次直接保留未与 seed 比较的候选。 | 每次启动先实测当前源码。混合模式单独保存已保留源码的本地与平台时间，本地持平直接结束。仅本地模式在初筛胜出后做 B-A-A-B 成组复测，取较慢 B 对较快 A；混合模式本地只做初筛。平台默认 8% 筛选，暂时领先的候选再 Submit 一次，记录两个 ID，按较慢的结果判。阈值是策略参数，没有统计显著性含义；平台父版仍可能是异常值。 |
| ncu | 旧流程采前 20 次 launch，输入构造会抢走预算。缺失 SOL 指标默认 0，采集失败也可能解析出结果。 | 只在 solution 的 NVTX push/pop 范围 replay；查询本机指标、拒绝错误退出，缺数显示 nan，SOL 不全时标 unknown。摘要仍是**采一次、分层展示**。自动 profile 后续改为只选本地最耗时的 shape；手动一次采全部 shape 时同名 kernel 仍会合并；tensor pipe、stall 和带宽只能定位下一步实验，不能证明使用了 WGMMA 或 TMA。需对重点 shape 核对 SASS、每 CTA 的 waves 和可用异步搬运计数。 |
| 自进化与 token | 原先最优轨迹保留胜者的假设，败者多只剩类别。tie、WA 甚至基础设施失败也会把预写的失败解释存作 trap。连续停滞时每轮重复反思。 | 提示含最近八轮的实验描述、时间戳、后端、预测、结果和错误，以及父版主要耗时用例；记录候选/父版哈希，检查报告与有限正预测，编译器诊断截短。平局和无效轮不写 trap，胜负结论标待复验；在停滞阈值的倍数反思。仍只从当前父版编辑，尚无多父代调度，亦无语义模型验证“解释为真”。下一笔 token 应花在比较一个慢 shape 的父子差异。 |
| 模型与权限 | 旧 guard 比较 git 状态路径集合，忽略已有脏路径与 ignored 文件；非零 agent 退出仍然评测。原 custom 示例经 shell 展开 prompt。 | CLI 得到独立临时工作副本，失败、超时或副本里越界编辑时丢弃输出，只收允许的常规文件；超时清理进程组。预期命令为直接 argv。Codex 的 sandbox 参数已用 help 核对。Claude 许可弹窗、订阅额度与真实模型均待演练。没有自动重试有副作用的 Submit；额度失败应结束会话，保留父版。 |
| 反作弊与合规 | 原先 RunLab 在 guard 前执行，local 模式也可能占平台名额。正式 Submit 允许通过开关取消确认。 | 循环不执行实验室；正式 Run/Submit 都逐次确认，CLI 限两种语言并 lint，核对 Accepted 详情页源码。临时副本保护正常编辑，不构成 OS 隔离。原生候选以当前用户执行；独立低权限 worker、只读判卷、无浏览器凭据/网络依然是无人值守前的缺口。静态 lint 无法证明遵守算法约束。 |
| 并发与复用 | 平台锁只在单机生效。设计文档中多个模块实际仅 README；vendor 仅有计划。 | 同一 checkout 每题单驱动，同一用户的循环共享本机 GPU 锁。多机共享账号须集中到一个网页执行器；锁频、多机队列、超时后确认服务器状态、按时间预算分配名额仍待做。未引入第三方源码。 |

## 可复验步骤

CPU 上运行 `python -m pytest -q`。其中 `tests/test_search_pipeline.py` 通过真实 CLI、临时 git 仓库、子进程 agent 和替身 GPU worker 验证首次保留、配对样本、重启、回滚与归档；平台样本来自原有页面 fixture。

在专用 Hopper checkout 配好 Git 提交身份、Python 3.11+、CUDA 版 torch、nvcc、ncu 和已登录的 CLI 后运行：

```bash
export HARNESS_CUDA_ARCH=sm_90a
src=problems/gemm-relu/solution/solution.cu
python -m harness.local all --problem gemm-relu --file "$src"
python -m harness.profile --nvtx-range harness_solution -- python -m harness.local once --problem gemm-relu --file "$src"
python -m harness.loop --problem gemm-relu --eval local --agent codex --rounds 2
```

验收时要求六个性能 shape、边界检查及零数检查结果可追溯；profile 中出现候选 kernel 且不含 torch 随机输入 kernel；每个晋升有四个原始总时间，回滚后的源码哈希与父版一致。若 seed 在新随机样本上 WA，应先查看 case、seed 和零数差异，不能放宽参考校验。启动 platform 或混合模式会对 seed 真实提交一次；页面未确认前先用练习赛、有队长在场的单机演练。历史无后端或 contest 的旧数据保留在 JSONL 中，但不参与当前判定。

## 赛前七天

1. 第 1–2 天用有计数器权限的 Hopper 执行上述验收，固定工具链和机器，采同源码重复分布。带自己的合法 CUDA 候选各跑一轮 Codex 和 Claude，确认许可、回滚和归档。
2. 第 3–5 天用当日练习题做小型盲测，同时在租卡与 H20 测三种结构、逐 shape 对齐。记录绝对时间、相对次序和重复提交 ID，按差值分布设门槛，算清一轮消耗的网页名额和分钟数。
3. 第 6–7 天单账号限时演练。从新题签名、专项 verifier、正确 seed、首次得分，到单机网页确认逐步计时。把能稳定得分的版本先提交，再把名额分配给“预期增加的总分 / 占用分钟”最高的正确候选。正式赛规则、RunLab 和架构未确认项见 OPEN_QUESTIONS.md。

## 二次评审（基线 d08bbb6）

结论：a71c62f / d08bbb6 的方向可行，保留。临时工作副本隔离、B-A-A-B 成组复测（取较慢的 B 对较快的 A）、平台领先候选二次提交、强制要求假设与预测、只 profile 最慢形状，都是对的。本次修改三处：

| 问题 | 修改 |
|---|---|
| agent 工作副本缺 `problems/<slug>/local.py`，副本内 `python -m harness.local` 必然失败 | 加入 `local.py` 与 `scratch/profile_best.txt` |
| CuTe 本地绑定与平台不一致：按地址推算对齐、`cute.compile` 带未经验证的 `--gpu-arch` 选项 | 改为与 tensara `cast_to_cute` 完全相同：`from_dlpack(t, assumed_align=16)`、标量原样、`cute.compile(solution, *params)` 不带选项 |
| 搜索仍是单父代贪心爬山：总时间输了但在部分形状上赢了的候选被丢弃，而这正是 CompoundingKernel（保留全部正确版本）与 MAP-Elites/islands 所利用的"垫脚石" | 新增**逐形状冠军**（`digest.case_champions`，纯脚本）：每个用例上明显快于当前最优（同一后端口径）的正确候选，连同源码路径注入编码轮与反思轮提示，源码一并拷入工作副本；新增改动类别 `shape-dispatch`。agent 可按形状分派合并，反思轮须解释冠军在该形状上快的机制能否推广 |

仍未解决：多父代调度（从档案中非最优分支出发）；Codex `workspace-write` 沙箱内能否访问 GPU / 运行 nvcc 需在 GPU 机上实测；CuTe 编译目标（sm_90 vs sm_90a）与平台是否一致需实测。
