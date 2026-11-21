# harness/（人类所有 · agent 只读）

判卷人与护栏。设计见 `docs/ARCHITECTURE.md §3`，第三方来源见 `vendor/VENDOR.md`。**均未实现。**

计划的统一入口：`harness <subcommand> <problem_id> [options]`

| 目录 | 层 | 回答的问题 | 主要复用 |
|---|---|---|---|
| `platform/` | L0 | 平台会怎么编译、调用我的代码？ | Tensara engine |
| `lint/` | L1 | 会不会被平台静态检查拒绝？ | Tensara 禁用扫描 + KernelBench 静态检查 |
| `check/` | L1 | 在更宽的输入上对不对？有没有作弊迹象？ | Tensara checker + SOL-ExecBench reward_hack |
| `bench/` | L2 | 按九坤口径多快？几分？是否真的比当前最优快？ | SOL-ExecBench clock_lock/timing + 自写九坤口径与 ABBA |
| `profile/` | L3 | 为什么慢？离 H20 极限多远？ | KernelAgent ncu_profiler/roofline |
| `archive/` `memory/` | L4 | 试过什么、哪些版本正确、学到了什么？ | 思路：CompoundingKernel、KernelArc、KernelLife |
| `pack/` | L5 | 能否生成合规提交物？ | 自写 |
| `guard/` | 护栏 | agent 有没有越界？ | 自写 |
| `loop/` | 驱动 | 如何一轮轮无人值守地跑？ | autokernel 循环 + bwrap 沙箱 |

## 通用约定

- 机器可读 JSON 到 stdout，人读日志到 stderr。
- 退出码：`0` 通过；`1` 被测对象不合格；`2` harness 自身错误（区分基础设施故障与 kernel 失败）。
- 题目参数只从 `problems/<id>/def.py` 读取，不接受命令行覆盖精度或 shape。
- 每次调用使用新随机种子并写入输出，便于复现。

## B 轨（平台，无 ncu）组件 —— 已实现

| 目录 | 作用 | 用法 |
|---|---|---|
| `platform_exec/` | Playwright 驱动官方平台 Run/Submit，解析结果，写 `archive/platform_results.jsonl` | `python -m harness.platform_exec run|submit|read|login` |
| `runlab/` | Run 实验室模板（CUDA / Triton）与 `LAB` 输出解析 | 见 `runlab/README.md` |
| `sol/` | 解析 SOL：每用例 bound、%SOL、分数上限 | `python -m harness.sol --problem gemm-relu ...` |

测试：`python -m pytest -q tests`（纯 CPU）。
