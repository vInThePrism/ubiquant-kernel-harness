# platform_exec — 官方平台执行器（B 轨）

在**你自己的机器**上运行（需要图形界面登录一次）。用 Playwright 驱动网页完成 Run / Submit 并读取结果。

```bash
pip install playwright && playwright install chromium
python -m harness.platform_exec login                 # 打开浏览器，手动用 GitHub 登录（只需一次）
python -m harness.platform_exec run    --contest practice-2026-11-21 --problem gemm-relu --lang cuda --file harness/runlab/cuda_lab.cu
python -m harness.platform_exec submit --contest practice-2026-11-21 --problem gemm-relu --lang triton --file sol.py --note v3
python -m harness.platform_exec read <submission_id>
```

- 输出一行 JSON（状态、Run 的 stdout、每用例耗时、总时间、分数、提交链接），并追加到 `archive/platform_results.jsonl`。
- 全局文件锁（默认 `~/.iquest-eval.lock`）：本机同一时刻只发起一个评测。
- 非 `practice*` 比赛的 submit 默认要求在终端输入 y 确认（正式赛自动化尚未获主办方许可）。
- 不处理任何凭据；会话保存在持久化浏览器目录（默认 `~/.iquest-playwright-profile`，可用 `IQUEST_PROFILE_DIR` 改）。
- 页面结构若改版，优先检查 `executor.py` 里的按钮名（Run / Submit / My submissions、语言按钮）和 `parsers.py`。

已知限制：选择器按 2026-11-21 的页面写成，未在真实平台上端到端跑过；首次使用请加 `--timeout` 并观察浏览器窗口。
