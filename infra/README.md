# infra — 运行环境

## 为什么 agent 必须在 GPU 机上
agent 执行的每条命令都在**它所在的机器**上运行。`bench` 要测 GPU，agent 就必须在有 GPU 的机器上。

```
你的笔记本 ──ssh──▶ 租来的 Hopper 机
                    ├── Claude Code / Codex CLI（订阅登录，不需要 API key）
                    ├── 本仓库
                    └── agent 在此运行，命令直接落在 GPU 上
```

## 机器要求
- 架构：**Hopper（sm_90）**。平台是 H20；H100/H200 同架构但算力/带宽比例不同，见 `docs/ARCHITECTURE.md §4`。
- 需要：能装 Triton、cutlass-dsl **4.3.5**、CUDA toolkit；**ncu 可用（已确认）**；最好有 root 以便锁频。
- 隔离用户（见下）也要能跑 ncu：部署时用 `agent` 用户实测。
- 数量：至少 1 卡。多题并行 bench 时 GPU 会成为瓶颈，见 `harness/loop/README.md`。

## 用户与权限（硬约束）
| 用户 | 角色 | 权限 |
|---|---|---|
| `owner`（你） | 仓库属主，运行 harness 校验清单生成 | 全部 |
| `agent` | 运行 Claude Code / Codex | 只能写 `problems/<id>/{solution,scratch}/`、`notes.md`、`results.tsv`；对 `harness/`、`reference/`、`problem.yaml`、`docs/` 只读 |

无人值守时 agent 会被配置为不逐条确认命令，所以这层隔离是**必须**，不是可选项。

## 待补文件（实现阶段）
- `setup_gpu_box.sh`：装依赖、建用户、设权限、生成校验清单
- `versions.lock`：Triton/PyTorch/CUDA/cutlass-dsl 的固定版本（对齐平台镜像，未公布的部分记"未知"）
- agent 的权限允许清单（Claude Code / Codex 各一份）
