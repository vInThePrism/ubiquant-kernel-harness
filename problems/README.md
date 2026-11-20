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
├── problem.yaml     人类所有  题目参数（见下）
├── reference/       人类所有  本地参考实现（只用于评测对照，不是提交物；可用 PyTorch）
├── spec/            人类所有  题面原文，gitignore，不入库
├── solution/        agent 可写  唯一的提交源文件
├── scratch/         agent 可写  实验草稿，gitignore，不打包
├── notes.md         agent 可写  事实、有效/无效思路、待人类确认
└── results.tsv      agent 可写  每轮实验日志（列定义见 PROGRAM.md；由循环创建）
```

## problem.yaml 字段

| 字段 | 含义 |
|---|---|
| `id`、`title`、`base_score` | 题目标识与基础分 |
| `spec_status` | `pending`（题面未抄录）/ `captured` |
| `language` | `cuda_cpp` / `triton` / `cute_dsl`（平台编辑器决定接口） |
| `entry` | 平台编辑器生成的入口签名，**不得改** |
| `solution_file` | `solution/` 下的单个源文件名 |
| `dtypes`、`tolerance` | 各 dtype 与 atol/rtol（以题面为准） |
| `correctness_shapes` | `check` 用，必须是 `perf_cases` 的超集 |
| `perf_cases` | 性能用例列表（共 n 个，每个权重 `base_score/n`） |
| `baseline_ms` | 标程时间（开赛时冻结公布；未知时留空，bench 用 reference 代理并标注） |
| `constraints` | 题面特有的实现约束（融合方式、禁用项）——数值通过不能豁免 |
| `extra_checks` | 题目专项检查（如逐位批不变性） |
