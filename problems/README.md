# problems — 五道题

| id | 题 | 基础分 |
|---|---|---|
| `swiglu_bwd` | SwiGLU backward | 1000 |
| `sink_attention` | Sink attention | 1000 |
| `batch_invariant_gqa` | Batch-invariant GQA | 1000 |
| `isa_indexer` | ISA indexer | 1500 |
| `fp8_moe` | FP8 MoE | 1500 |

题面在比赛平台上，**报名通过后才可见**，开赛前没有其他提前资料。下面所有 `TBD` 都等题面。

## 每题目录

```
problems/<id>/
├── def.py           人类所有  Tensara 格式题目定义：继承 Problem，含 reference、generate_test_cases、verify_result、parameters、get_flops
├── problem.md       人类所有  Tensara 格式参数表（YAML front matter），用于生成与平台一致的起始代码
├── spec/            人类所有  题面原文，gitignore，不入库
├── solution/        agent 可写  唯一的提交源文件
├── scratch/         agent 可写  草稿与日志，gitignore，不打包
├── notes.md         agent 可写  事实、人类约束、参考实现、待人类确认
├── round_report.md  agent 可写  本轮报告，驱动读取后清空
├── wins_traps.md    驱动写      有效经验 ≤16 条 + 踩坑 ≤16 条，agent 只读
└── results.tsv      驱动写      每轮记录
```

## def.py 里除 Tensara 标准字段外的比赛字段（类属性）

| 字段 | 含义 |
|---|---|
| `base_score` | 基础分（1000 / 1500） |
| `perf_case_names` | 哪些测试用例是性能用例（共 n 个，各占 base_score/n） |
| `baseline_ms` | 标程各用例耗时（开赛时公布；未知时为空，bench 用 reference 代理并标注） |
| `extra_shapes` | check 额外覆盖的 shape（边界、非 2 的幂），须 ⊇ 性能用例 |
| `constraints` | 题面特有的实现约束（融合方式等），数值通过不能豁免 |
| `extra_checks` | 专项检查名，如 `batch_invariance` |

写法参考 `vendor/tensara-problems-examples/`（引入后）。
