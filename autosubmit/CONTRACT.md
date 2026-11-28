# 稳定提交层 ↔ 实现层 契约（CONTRACT_VERSION = 1）

仓库分两层：

| 层 | 目录 | 谁改 | 变不变 |
|---|---|---|---|
| **稳定提交层** | `autosubmit/`、`开始比赛.command` | 只有人，且要同步改本文件与 `tests/test_autosubmit_contract.py` | 比赛期间冻结 |
| **实现层** | `harness/`、`AGENTS.md`、`problems/*/` 的解与笔记、prompt、搜索策略 | 人和 agent 随便迭代 | 随时变 |

## 稳定层负责（实现层不得自己做）
1. 平台登录检测、找本场全部题目、抓题面与起始代码到 `problems/<slug>/spec/`，缺省时生成 `problems/<slug>/problem.toml`。
2. **一切平台调用**：`python -m autosubmit {submit|run|read|fetch|login} ...`。实现层不得自己开浏览器或调平台。
3. 记账：每次 submit/run 追加一行到 `archive/platform_results.jsonl`（字段见下）。
4. **名额硬上限**：在评测锁内对照 `archive/autosubmit_limits.json` 检查整场总数、每题本轮配额、连续 3 次 `HARNESS_ERROR` 熔断；超限返回 `BUDGET_EXHAUSTED` 且不碰网页、不记账。
5. 多题调度：配额分配、启动/重启实现层进程、1.5 倍封顶判定、状态表 `archive/auto_status.md`、通知。

## 实现层只需提供 `autosubmit/hooks.toml` 里的三条命令

| hook | 输入 | 必须做到 |
|---|---|---|
| `seed` | `{url} {slug} {agent} {teacher} {lang}`，题面已在 `spec/` | 写 `notes.md` 与解文件；退出码 0 时 `problem.toml` 的 `solution` 指向的文件存在、通过 lint，且（当前实现）已用 `autosubmit run` 在平台 sample 上通过。可补 `base`、`t_std_ms`（毫秒）、`oracle`。 |
| `search` | `{slug} {agents} {teacher} {lang} {rounds} {allowance} [{target_us}]` | 循环生成候选，可随意用 `python -m autosubmit run`（不占名额）验证，并**只经** `python -m autosubmit submit --contest C --problem S --lang L --file F` 提交；最多交 `{allowance}` 次；最好成绩 ≤ `{target_us}` 时退出。可随时退出，稳定层会重启。最终最好的解留在 `solution` 路径。 |
| `lint` | `{lang} {file}` | 平台等价静态检查，违规时退出码非 0。 |

实现层整个重写（换 agent 框架、换语言、换搜索算法）都可以，只要这三条命令的语义不变。命令行改了就改 `hooks.toml`。

## 数据格式（两层共享，只增不改）
- `problems/<slug>/problem.toml`：`contest`、`lang`、`solution`、`base`，可选 `t_std_ms`。
- `submit --repeat N`（2026-11-28 增）：同源码复测。只在该源码已有的确定结果全是 ACCEPTED 且少于 N 次时再交一次，
  记账行多一个 `repeat_of`（上一次的 submission_id）；仍受名额硬上限约束。不带 `--repeat` 时行为不变：同源码永不重复提交。
  对应 ForgeKernel 竞赛 harness 的 `candidate repeat`（官网结果在噪声内时，同一份字节再测一次）。
- `archive/platform_results.jsonl` 每行：`ts, cmd(submit|run), contest, problem, lang, file, note, code_sha256, status, total_us, points, cases[{name,runtime_us}], submission_id, url, error/reason`。
- `submit` 的 stdout 最后一行是同一条 JSON；`status` ∈ `ACCEPTED | WRONG_ANSWER | COMPILE_ERROR | RUNTIME_ERROR | TIME_LIMIT_EXCEEDED | MEMORY_LIMIT_EXCEEDED | ERROR | HARNESS_ERROR | LINT_ERROR | BUDGET_EXHAUSTED | CANCELLED`。

## 守护
`tests/test_autosubmit_contract.py` 检查：稳定层不 import 实现层；hooks 能渲染；实现层仍接受 hook 参数；lint 退出码；名额上限与熔断；超限时 submit 不碰浏览器。改实现层后跑 `python -m pytest tests/test_autosubmit_contract.py`。
