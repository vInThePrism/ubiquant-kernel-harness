# profile — L3 瓶颈诊断

**复用**：KernelAgent `ncu_profiler.py`（约 30 个精选 ncu 指标）、`ncu_roofline.py`（瓶颈分类）、`metric_schema.py`、`gpu_specs_database.py`（**加 H20 条目**）；flashinfer-contest `extract_ncu_metrics.py`（紧凑表）。
**为什么两阶段**（KernelPro）：几百个原始指标会挤掉上下文、分散注意力。

## 输出内容
1. 实际启动的 kernel 列表（发现隐藏的额外 kernel、memset）。
2. 第一阶段：roofline 分类（访存 / 计算 / 利用率不足），拐点按 **H20** 规格。
3. 第二阶段：只展开该类相关指标（访存 → DRAM/L2/合并访存；计算 → tensor pipe、stall 原因；利用率 → occupancy 限制因素、波数）。
4. 距 H20 理论极限（SOL）的差距。

`{"kernels": [...], "bottleneck": "memory|compute|underutilized", "metrics": {...}, "sol_gap": ..., "notes": [...]}`

## 备注
- ncu 是主路径（租卡已确认有权限）。agent 在 bwrap 沙箱里与你是同一系统用户，权限一致。
- ncu 失败 → 退出码 2，不静默降级。
- 本地卡若不是 H20，百分比类指标只能参考，瓶颈类型判断按 H20 规格重算。
