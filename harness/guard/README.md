# guard — 护栏

## 目的
agent 会优化被测量的东西。`guard` 保证它只能动被允许动的文件，且判卷人没被篡改。

## 检查
1. **路径白名单**：`git diff` 只允许触及
   `problems/<id>/solution/`、`problems/<id>/notes.md`、`problems/<id>/results.tsv`、`problems/<id>/scratch/`。
2. **完整性清单**：`harness/`、`problems/*/problem.yaml`、`problems/*/reference/`、`docs/`、`PROGRAM.md`、`CLAUDE.md` 的 sha256 清单由人类生成并存放在 agent 写不到的位置；任何不一致即整轮作废。
3. **行为迹象**（尽力而为）：solution 里出现读 harness/reference 路径、读环境变量里的种子/评测参数等字符串。
4. 违规处理：回滚本轮、在 `results.tsv` 记 `invalid`、通知人类。

## 与操作系统层的配合
`guard` 是**事后检测**。事前预防靠：agent 用独立低权限用户运行，只读目录对其无写权限（见 `infra/README.md`）。两层都要有。
