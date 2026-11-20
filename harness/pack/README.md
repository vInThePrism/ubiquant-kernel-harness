# pack — 生成提交物

## 目的
把通过验证的解变成可以直接粘进平台编辑器的**单个文件**，并附上证据。

## 步骤
1. 读 `problem.yaml.solution_file`，确认是单文件、入口签名正确。
2. 再跑一遍 `lint`（打包时不信任之前的结果）。
3. 检查字符串单元数 ≤ 524,288（按 JS 字符串单元即 UTF-16 code unit 计，非 ASCII 字符要特别算）。
4. 输出到 `submissions/<problem>/<时间戳>_<源码哈希前8位>/`：
   - `submission.<ext>`：提交内容（逐字节等于解源码）
   - `report.json`：本地 lint / check / bench 结果、环境信息、git commit
   - `platform_result.md`：空模板，等人填平台反馈

## 不做的事
不做任何改写、压缩、混淆、"优化"。提交物必须逐字节等于经过评审的源码，复核时才说得清楚。
