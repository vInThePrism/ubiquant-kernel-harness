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
- 数量：至少 1 卡。多题并行 bench 时 GPU 会成为瓶颈，见 `harness/loop/README.md`。

## 隔离方式
agent 在 **bwrap 沙箱**中运行（细节见 `harness/loop/README.md`）：仓库只读，只有解目录可写。agent 与你是同一系统用户，所以 ncu 权限一致，不需要额外的低权限用户。需要安装 `bubblewrap`。

## 待补文件（实现阶段）
- `setup_gpu_box.sh`：装依赖、建用户、设权限、生成校验清单
- `versions.lock`：Triton/PyTorch/CUDA/cutlass-dsl 的固定版本（对齐平台镜像，未公布的部分记"未知"）
- bwrap 启动封装；agent 的命令允许清单（Claude Code / Codex 各一份）
