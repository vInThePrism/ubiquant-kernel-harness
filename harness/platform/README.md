# platform — L0 平台镜像

**复用**：`vendor/tensara-engine/`（`problem.py`、`utils.py`、`runner.py`）。
**为什么**：平台高度疑似基于 Tensara（`docs/RESEARCH.md §0`）。跑平台用的同一套编译、传参、校验代码，比自己模仿更可靠。

## 我们写的适配层
- 去掉 Modal / FastAPI 依赖，提供 Python API：`compile(problem, language, source)`、`run_checker(...)`、`run_sample(...)`。
- 从 `problems/<id>/problem.md` 的参数表生成起始代码（移植 `starter.ts` 逻辑），用于和平台编辑器比对。
- 读取 `def.py` 中的比赛字段（见 `problems/README.md`）。

## 未验证前的退路
若模拟题证明平台不是 Tensara 系：改以 SOL-ExecBench 的 `definition.json + workload.jsonl + solution` 格式为底座，上层接口不变。
