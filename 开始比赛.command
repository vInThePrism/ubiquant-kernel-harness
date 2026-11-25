#!/bin/bash
# 双击运行：登录检查 → 抓本场全部题 → agent 写种子解 → 多题并行自动搜索并提交（共用 100 次名额）。
# 随时可以关窗口；再次双击会接着跑，已有成绩不重测。
cd "$(dirname "$0")" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
[ -s "$HOME/.nvm/nvm.sh" ] && ! command -v codex >/dev/null && . "$HOME/.nvm/nvm.sh" >/dev/null 2>&1

finish() { echo; read -r -p "按回车关闭窗口" _; exit "${1:-0}"; }
echo "== 九坤练习赛 一键自动搜索 =="

GIT_TERMINAL_PROMPT=0 git pull --ff-only -q 2>/dev/null && echo "✓ 仓库已更新到最新" || echo "（跳过 git pull）"

# 1) Python ≥ 3.11 的虚拟环境
ok311() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; }
if ! ok311 .venv/bin/python; then
  PY=""
  for c in python3.13 python3.12 python3.11 /opt/homebrew/bin/python3 python3 "$HOME/miniconda3/bin/python3" "$HOME/anaconda3/bin/python3"; do
    command -v "$c" >/dev/null 2>&1 && ok311 "$c" && { PY="$c"; break; }
  done
  if [ -z "$PY" ] && command -v brew >/dev/null; then
    echo "安装 Python 3.12（一次性）……"; brew install -q python@3.12 && PY=/opt/homebrew/bin/python3.12
  fi
  [ -z "$PY" ] && { echo "✗ 需要 Python 3.11+：装 Homebrew 后重试，或 https://www.python.org/downloads/"; finish 1; }
  rm -rf .venv && "$PY" -m venv .venv || finish 1
fi
export PATH="$PWD/.venv/bin:$PATH"   # agent 里的 python 也用这个环境
python -c 'import playwright' 2>/dev/null || { echo "安装 playwright（一次性）……"; pip install -q playwright || finish 1; }
python -m playwright install chromium >/dev/null 2>&1 || { echo "✗ chromium 安装失败"; finish 1; }
echo "✓ Python 环境就绪：$(python --version)"

# 2) agent 命令行
if ! command -v codex >/dev/null && ! command -v claude >/dev/null; then
  echo "✗ 没找到 codex 或 claude 命令行。安装其一并登录后再双击："
  echo "   npm i -g @openai/codex && codex login     或     npm i -g @anthropic-ai/claude-code && claude"
  finish 1
fi

# 3) 比赛网址（记住上次填的）
LAST=$(cat .auto_url 2>/dev/null || echo "https://competition.iquestlab.com/contests/practice-2026-11-25/problems/matrix-power")
URL=$(osascript -e "text returned of (display dialog \"比赛或任意一道题的网址：\" default answer \"$LAST\" with title \"九坤练习赛\")" 2>/dev/null) || { echo "已取消"; finish 0; }
[ -z "$URL" ] && URL="$LAST"
echo "$URL" > .auto_url
# 可选：在 .auto_args 里写额外参数，例如  --budget 100 --agent codex,claude --parallel 3
EXTRA=$(cat .auto_args 2>/dev/null)

# 4) 防睡眠，开跑
caffeinate -dims -w $$ &
python -m harness.auto "$URL" $EXTRA
finish $?
