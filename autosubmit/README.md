# autosubmit — 稳定的自动提交层

双击仓库根目录的 `开始比赛.command`（= `python -m autosubmit auto <网址>`）。分层与接口见 [CONTRACT.md](CONTRACT.md)，网页选择器与平台实测细节见 [PLATFORM_NOTES.md](PLATFORM_NOTES.md)。

```bash
python -m autosubmit auto URL [--budget 100] [--agent codex,claude] [--parallel 3] [--only slug ...]
python -m autosubmit login | fetch URL | submit/run --contest C --problem S --lang cuda --file F | read ID
```
