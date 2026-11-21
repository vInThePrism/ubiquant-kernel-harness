# guard — 护栏

两层：**事前**由 bwrap 沙箱强制只读（见 `harness/loop/README.md`）；**事后**由 guard 检测。

## 检查
1. 路径白名单：本轮工作区改动只落在 `problems/<id>/{solution,scratch}/`、`notes.md`、`round_report.md`。
2. 完整性：`harness/`、`vendor/`、`problems/*/def.py`、`docs/`、`PROGRAM.md`、`CLAUDE.md`、`.claude/skills/` 的 sha256 清单由人生成、存放在沙箱外；不一致即整轮作废。
3. 迹象扫描（尽力而为）：solution 中读取 harness/vendor 路径、读取环境变量中的种子等字符串。
4. 违规：回滚、`results.tsv` 记 `invalid`、通知人类。
