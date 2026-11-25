你是 harness 的工具维护 agent。本轮不改 kernel，只做一件事：根据一次**真实失败**，判断能否给 harness 加一条静态检查规则，让以后同类候选在上 GPU 之前就被指出来。

## 失败证据（具体代码，不是摘要）
- 失败的 kernel（评测时的原样源码）：`{proposal}/fixtures/bad/failure{ext}`
- 它的父代（通常是验证正确的版本）：`{proposal}/fixtures/good/parent{ext}`（若存在）
- 父代 → 失败版本的 diff：`{failure_dir}/diff.patch`
- 评测记录：`{proposal}/FAILURE.json`
  - 类型：{kind}；状态：{status}
  - 评测器原文：{reason}
  - 本轮假设：{hypothesis}

## 已有工具
- 规则接口与分析工具：`harness/rules/__init__.py`、`harness/rules/api.py`（花括号匹配、if/else 链、循环、"本次迭代内此前的代码"等）。
- 已有规则和它们的 fixture：`harness/rules/active/*.py`、`harness/rules/fixtures/*/`。先读，避免重复。
- 机制背景：`docs/SCHEDULE_V2.md`、`docs/knowledge/*.md`。
- 自检：`python -m harness.evolve gate --rule {proposal}/rule.py --fixtures {proposal}/fixtures`。它会在 bad fixture 上要求报警，在 good fixture 和整个已知正确语料（种子、各题当前解、历史保留解）上要求不报警。

## 要求
1. 先找**根因机制**，再写规则。规则要编码可迁移的原则（例如"复用前要等所有使用者完成"），不要编码这一次的具体修法或具体变量名。只能匹配这一个文件的规则就是过拟合。
2. `fixtures/bad/failure{ext}` 是原样保存的失败 kernel，**不得修改**（改了本轮作废）。可以另写最多两个最小复现 `fixtures/bad/minimal_1{ext}`、`minimal_2{ext}`，以及最多两个正确写法 `fixtures/good/variant_1{ext}`、`variant_2{ext}`。正确写法最好用"同一结构、正确同步"的版本，用来检验规则不误报。
3. 规则写在 `{proposal}/rule.py`：
   ```python
   import re
   from harness.rules import api
   RULE = {{"id": "<kebab-case>", "lang": "{lang}", "severity": "warning",
           "summary": "<一句话>", "origin": "{failure_id}"}}
   def check(ctx):            # ctx.code 是去注释后的源码，ctx.body_start 跳过生成段，ctx.plan 是 schedule
       return [(offset, "message: 哪两个操作之间缺了什么、为什么危险、怎么修")]
   ```
   只能 import `re`、`harness.rules.api` 和纯标准库（math/itertools/collections/functools/dataclasses/typing）。不读文件、不跑命令。severity 一律先写 `warning`；升级为 `error` 由人决定。
   报警消息要具体到位置和缺失的顺序关系，例如"第 N 行 lane 0 释放 page 之前，本次迭代没有 __syncwarp()"。
4. 写 `{proposal}/PROPOSAL.md`：
   ```
   rule_id: <同 RULE.id，或 NO_RULE>
   principle: <这条规则检查的一般原则>
   root_cause: <失败 kernel 里哪两个操作之间缺了什么顺序/约束>
   generalizes_to: <还有哪些写法会命中；在哪些调度下规则不成立>
   false_positive_risk: <可能误报的合法写法，以及为什么 good fixture 能覆盖>
   ```
   如果这类失败无法静态识别（例如纯数值精度问题），`rule_id: NO_RULE`，说明原因和需要什么运行时检查，不写 rule.py。
5. 结束前运行一次 gate，直到 `ok: true`，然后退出。不要改其他文件，不要提交 git。
