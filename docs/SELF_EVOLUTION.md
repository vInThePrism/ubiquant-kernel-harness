# Harness 自进化：一次失败，两份改动

一次失败可以带来两份改动：一份修这个 kernel，一份让 harness 以后能自己认出这类问题。第二份就是 harness 的自进化。
本仓库的做法遵循两条原则：

1. **保留具体代码，不保留 agent 写的经验总结。** 一句"遇到 page 回收 bug 就加 warp sync"会被套用到所有场景。真正可迁移的是"复用前要等所有使用者完成"这条原则，而判断它在哪些调度下成立，靠的是能重跑的好例子和坏例子。
2. **工具改动要先过验证，再由人合入。** agent 写的规则必须抓住保留下来的失败，同时不能误报任何已知正确的 kernel。验证通过后，仍由人决定是否启用。

## 流程

```
候选 kernel ──lint──schedule──规则──► GPU 评测
                                   │
                         失败（WA / 运行时错误 / sanitizer / 超时 / 编译逃逸）
                                   ▼
archive/failures/<slug>/<ts>/  kernel.cu（原样） parent.cu  diff.patch  failure.json
                                   │  新签名（novel）且开了 --evolve
                                   ▼
harness/rules/proposed/<id>/   fixtures/bad/failure.cu（驱动放入，agent 不可改）
                               fixtures/good/parent.cu
                               rule.py + PROPOSAL.md（agent 在沙箱里写）
                                   │  gate（子进程）：bad 必报警；good fixture 与已知正确语料必须静默；
                                   │  只许 import re/harness.rules.api/纯标准库；每个文件 < 2 s
                                   ▼
             人：python -m harness.evolve accept <id> [--severity error]
                                   ▼
harness/rules/active/<rule>.py  +  harness/rules/fixtures/<rule>/{bad,good}/
   → tests/test_rules.py 自动把 fixture 变成回归测试；之后每轮候选都会跑这条规则
```

| 步骤 | 位置 | 说明 |
|---|---|---|
| 失败语料 | `harness/evolve/corpus.py` | 只记录真正跑过评测的失败。签名会抹掉数字和路径，同类失败只算一次 novel。原样保存 kernel、父代和 diff，记录评测器原文、规则命中和 evidence 路径。 |
| 编码轮引用 | `driver.run_agent` | 编码 agent 能读到本题和机制相近的其他题的失败目录（源码 + diff），prompt 只列路径和一行原因。 |
| 规则引擎 | `harness/rules/` | `api.py` 提供花括号匹配、if/else 链、循环、"本次迭代内此前的代码"、pipeline 别名等分析工具。`error` 级规则在上 GPU 前拦下候选（`Rule Error`）；`warning` 级规则写进反馈。preflight 同样运行这些规则。 |
| 提议 | `harness/evolve/propose.py`、`tool_prompt.md` | 复用编码轮的沙箱：agent 只能写 `rule.py`、`PROPOSAL.md`、两个最小复现和两个正确变体。改动保存下来的失败 kernel 会让本轮作废（rc 126）。无法静态识别的失败写 `NO_RULE`，失败本身仍留在语料里。 |
| 验证 | `harness/evolve/gate.py` | 在子进程里运行（防止规则卡死或改动驱动），带超时。已知正确语料包括：种子、各题当前解、所有 good fixture、`rounds.jsonl` 里 keep 且哈希一致的历史解。 |
| 合入 | `evolve accept` | 合入前重新跑一次 gate，再把规则和 fixture 装进 active。默认 `warning`，升级为 `error` 由人决定。 |
| 回看 | `evolve stats` | 每条规则报警之后 GPU 的实际结果：`then_correct` 是疑似误报，应补一个 good fixture 或收窄规则；`then_failed` 说明规则有预测力。 |

## 命令

```bash
python -m harness.loop --problem sink_attention --agent claude --eval local --evolve   # 新失败自动起草规则
python -m harness.evolve list                     # 失败语料与提议状态
python -m harness.evolve show sink_attention/1732...
python -m harness.evolve propose sink_attention/1732... --agent codex   # 手动对某个失败起草
python -m harness.evolve gate --rule harness/rules/proposed/<id>/rule.py
python -m harness.evolve accept sink_attention/1732... [--severity error]
python -m harness.evolve check --file problems/x/solution/solution.cu
python -m harness.evolve stats
```

## 现有规则

| 规则 | 级别 | 来源 |
|---|---|---|
| `syncthreads-in-role-branch` | error | warp 分工后，CTA 级 barrier（或 pipeline init）落进了只有部分 warp 会进入的分支 |
| `elected-publish-without-warp-sync` | warning | 课件中 page free 的例子：lane 0 发布释放之前，本次迭代里没有 `__syncwarp()` |
| `consumer-release-before-wgmma-wait` | warning | wgmma 异步读 smem，slot 在 `wgmma.wait_group` 之前就被 release |
| `sm90a-asm-unguarded` | error | **本次开发中真实发生的编译逃逸**：nvcc 13.0.88 `-arch=sm_90a` 会同时生成 compute_90 PTX，裸写的 wgmma / setmaxnreg 让 ptxas 报错。失败的 kernel 原样保存在 `fixtures/sm90a-asm-unguarded/bad/` |

最后一条规则完整走过一遍上面的流程：lint 和 schedule 都通过、真实编译失败，然后保留具体 kernel，写一条规则，gate 验证它在 2 个坏例子上报警、在 2 个好例子和 8 个已知正确 kernel 上静默，最后合入。
它还反过来修正了已有的 fixture：wgmma 相关的 fixture 原本也没加 guard，新规则使它们改成了能真实编译的写法（`tests/test_rules.py` 在有 nvcc 时检查每个 good fixture 都能编译）。

## 已有的同类机制

- `harness/loop/reducer.py`：同一个 schedule 错误重复出现时，自动用删行法缩成最小复现，作为 pytest 回归样例。这处理的是"工具已经能识别"的错误。
- `harness/evolve` 处理的是工具还识别不了、要上 GPU 才暴露的失败。
