#!/bin/bash
set -e
cd "$(dirname "$0")"
export HARNESS_GPU_SSH="${HARNESS_GPU_SSH:-iquest-h20}"
export AUTOSUBMIT_HOOKS="$PWD/harness/loop/dual_hooks.toml"
export HARNESS_NCU="${HARNESS_NCU:-auto}"         # 有计数器权限（如租的 H100）就用 ncu；无权限时第一次失败后自动关闭
# 大卡（H100/H200 等）当 A 轨时，计时区默认只让 kernel 用 78 个 SM 来模拟 H20（启动时自检）；HARNESS_EMULATE_SMS=0 关闭
export HARNESS_TIMING="${HARNESS_TIMING:-kernel}" # A 轨只计 solution（清零不计时），与平台逐用例时间对齐

if [[ ! "$HARNESS_GPU_SSH" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.@-]*$ ]]; then
  echo "请设置有效的 SSH 主机别名。"
  exit 1
fi
if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$HARNESS_GPU_SSH" true 2>/dev/null; then
  echo "提示：$HARNESS_GPU_SSH 还不能免密登录。断线后将无法自动重连。"
  echo "      双击「配置H20免密.command」一次即可（之后断线会自动重连）。现在继续用密码登录。"
fi
if [ -z "${HARNESS_GPU_CONTROL_PATH:-}" ]; then
  socket_dir=$(mktemp -d /tmp/iquest-gpu-ssh.XXXXXX)
  export HARNESS_GPU_CONTROL_PATH="$socket_dir/control"
  close_ssh() {
    ssh -S "$HARNESS_GPU_CONTROL_PATH" -O exit "$HARNESS_GPU_SSH" >/dev/null 2>&1 || true
    rmdir "$socket_dir" 2>/dev/null || true
  }
  trap close_ssh EXIT
  if ! ssh -M -S "$HARNESS_GPU_CONTROL_PATH" -fnNT -o StrictHostKeyChecking=yes \
      -o ConnectTimeout=10 -o ServerAliveInterval=20 -o ServerAliveCountMax=3 "$HARNESS_GPU_SSH"; then
    echo "无法连接远程 GPU：$HARNESS_GPU_SSH。请检查 SSH 别名、服务器指纹和登录方式。"
    exit 1
  fi
fi
# 运行期间不让 Mac 休眠（休眠会断网：2026-11-26 夜里断网 3.5 小时）。合盖仍会睡，除非接电源和外接显示器。
caffeinate -dimsu -w $$ >/dev/null 2>&1 &
# 另开一个终端窗口显示实时进度（关掉它不影响搜索）
open "$PWD/看进度.command" 2>/dev/null || true
if [ "$#" -gt 0 ]; then
  .venv/bin/python -m autosubmit auto "$@"
else
  ./开始比赛.command
fi
