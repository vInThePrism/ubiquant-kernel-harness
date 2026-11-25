# vendor/ — 第三方代码引入清单

原则：**原样引入、固定 commit、保留原 LICENSE**；我们的修改不写在 vendor/ 里，而是写在 `harness/` 的适配层（包装、子类化、打补丁）。这样上游更新或排查问题时，能清楚分出"别人的代码"和"我们的改动"。

状态：**尚未引入**（当前为设计阶段）。实现时按下表执行，引入后把"状态"改为 ✅。

| 目录 | 上游 | commit（2026-11-21 读取） | License | 引入的文件 | 状态 |
|---|---|---|---|---|---|
| `vendor/tensara-engine/` | tensara/tensara | `fae96618976c` | GPL-3.0 | `engine/problem.py`、`engine/utils.py`、`engine/runner.py`、`engine/tolerance.py`；`src/utils/starter.ts`（只作对照，用来生成与平台一致的起始代码） | ⬜ |
| `vendor/tensara-problems-examples/` | tensara/problems | `5adad3f4874d` | 见上游 | 2–3 个题目样例（`scaled-dot-attention`、`mxfp8-gemm`）作 `def.py` 写法参考 | ⬜ |
| `vendor/sol-execbench-bench/` | NVIDIA/SOL-ExecBench | `a9fa0804c793` | Apache-2.0 | `src/sol_execbench/core/bench/{reward_hack,clock_lock,timing,cupti_utils,correctness,utils}.py`、`config/device_config.py` | ⬜ |
| `vendor/kernelagent-ncu/` | meta-pytorch/KernelAgent | `e0647170da36` | Apache-2.0 | `kernel_perf_agent/kernel_opt/{profiler/ncu_profiler.py, roofline/ncu_roofline.py, diagnose_prompt/metric_schema.py, diagnose_prompt/gpu_specs.py, diagnose_prompt/gpu_specs_database.py}` | ⬜ |
| `vendor/kernelbench-static/` | ScalingIntelligence/KernelBench | `423217d9fda9` | MIT | `src/kernelbench/kernel_static_checker.py` | ⬜ |
| `vendor/flashinfer-contest-skill/` | syhya/mlsys26-flashinfer-contest | `e82b04107dbd` | Apache-2.0 | `agent-assisted/skills/flashinfer-b200-contest-optimizer/`（SKILL.md、references/、scripts/extract_ncu_metrics.py、scripts/record_best_result.py） | ⬜ |
| `vendor/autokernel-program/` | RightNow-AI/autokernel | `49302f8b0ec9` | MIT | `program.md`（循环规程与优化 playbook） | ⬜ |

| `vendor/forgekernel/` | OpenBMB/ForgeKernel | `b2c8ae851` (2026-11-11) | Apache-2.0 | `milestone.py`、`resume/`、`loop/kb_lint.py`、`meta/`、`meta_milestone.md`、`docs/milestones-template.md`、`hw_kb/cutedsl/sm90/`、`kernels/**/h100/`、两个上游测试（清单见 `vendor/forgekernel/UPSTREAM.md`） | ✅ |

只借思路、**不拷贝代码**：

| 上游 | commit | 原因 |
|---|---|---|
| gpu-mode/reference-kernels | `b239d59899f0` | 自定义 Researcher Reciprocity 许可，条款复杂；只借 recheck 计时思路 |
| alibaba/atrex-kernel-agent | `bf5557ac04f6` | 体量过大；借 ABBA 交替测量、Bubblewrap 沙箱的思路 |
| algorithmicsuperintelligence/openevolve | `4167db432572` | 后期按需 `pip install openevolve` 使用，不 vendor |
| SakanaAI/ShinkaEvolve | `706276f611be` | 同上 |

## License 注意

- 含 GPL-3.0 代码（Tensara）→ 本仓库保持私有即可；若公开，须整体按 GPL-3.0 发布。
- 这些都是 **harness** 代码，不进入提交平台的 kernel。提交的 kernel 若借鉴了第三方实现（如 DeepGEMM、Liger-Kernel、FlashAttention），按赛规"复用第三方代码须遵守相应许可"，在 `problems/<id>/notes.md` 记下来源，供晋级复核时说明。
