#!/bin/bash
# 一次性：给远程 H20 配好 SSH 密钥登录，让 harness 断线后能自动重连（只需输入一次服务器密码）。
set -e
HOST="${HARNESS_GPU_SSH:-iquest-h20}"
KEY="$HOME/.ssh/id_ed25519"
if [ ! -f "$KEY" ]; then
  ssh-keygen -t ed25519 -N "" -f "$KEY" -C "kernel-harness"
fi
echo "向 $HOST 安装公钥，接下来会提示输入一次服务器密码。"
if command -v ssh-copy-id >/dev/null; then
  ssh-copy-id -i "$KEY.pub" "$HOST"
else
  ssh "$HOST" 'umask 077; mkdir -p ~/.ssh; cat >> ~/.ssh/authorized_keys' < "$KEY.pub"
fi
if ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" true; then
  echo "完成：$HOST 已可免密登录。"
else
  echo "仍无法免密登录，请检查服务器是否允许公钥登录（sshd 的 PubkeyAuthentication）。"
  exit 1
fi
read -n 1 -s -r -p "按任意键关闭"
