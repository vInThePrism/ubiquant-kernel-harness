# submissions — 平台出口

平台没有后台提交接口，只能网页 Run/Submit，且同账号同时只有 1 个评测任务。所以这里是 harness 与平台之间唯一的、**由人把关**的接口。

## 目录结构

```
submissions/<problem_id>/<时间戳>_<源码哈希前8位>/
├── submission.<ext>      # 由 pack 生成，逐字节等于源码
├── report.json           # 本地 lint/check/bench 结果 + 环境 + git commit
└── platform_result.md    # 人填：平台 Run/Submit 的反馈
```

## platform_result.md 模板

```
- 时间（北京时间）：
- 操作：Run / Submit
- 状态：（ACCEPTED / 报错类型 / EVALUATION_IN_PROGRESS …）
- 报错信息与行号：
- 各用例耗时（若平台可见）：
- 平台分：
- 与本地分的差异观察：
```

## 提交纪律
1. 平台评测是**稀缺的排队资源**，不要拿它做调试循环；调试在本地做。
2. 每次平台反馈都记录下来，用来校准"本地分 ↔ 平台分"。
3. 在得到主办方对"浏览器自动化提交"的明确答复前，Submit 由人点击（见 `docs/OPEN_QUESTIONS.md`）。
4. 开赛前的提交不计入正式成绩；赛日开赛后立即重新提交候选解，之后每次提升都尽早提交（同分比首次达到的接收时间）。
