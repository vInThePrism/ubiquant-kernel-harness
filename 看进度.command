#!/bin/bash
# 实时进度面板：每道题在做什么、多久了、agent 是否还在输出、token 用量。只读文件，不占 token。
cd "$(dirname "$0")"
exec .venv/bin/python -m harness.loop.watch
