"""给 agent CLI 一个精简运行环境，省掉与本轮无关的上下文 token。

问题（2026-11-26 实测）：codex 每轮 17–31 万 token，输出只有 2–4k。原因之一是 CLI 会加载你个人的
插件、skills 和 MCP（日志里 agent 主动去读 superpowers 的 SKILL.md，还在反复重连 chatgpt.com 的 MCP）。

做法：
- codex：用 CODEX_HOME 指向 ~/.cache/kernel-harness/codex-home。里面只有登录凭据（链接到 ~/.codex/auth.json）
  和从你的 ~/.codex/config.toml 里挑出来的模型设置；没有 plugins / skills / mcp_servers。
  第一次使用前用 `codex login status` 验证能登录，失败就自动退回你的原配置。
- claude：用 `claude --help` 探测 CLI 支持哪些参数，只加支持的：
  --strict-mcp-config（不加载任何 MCP）、--setting-sources project（不读用户级设置里的插件）、
  --disable-slash-commands（不加载 skills）。
关闭：HARNESS_AGENT_LEAN=0。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tomllib
from pathlib import Path

LEAN_HOME = Path(os.getenv("HARNESS_CODEX_HOME", Path.home() / ".cache" / "kernel-harness" / "codex-home"))
KEEP_KEYS = ("model", "model_provider", "model_reasoning_effort", "model_reasoning_summary",
             "model_verbosity", "model_context_window", "preferred_auth_method", "forced_login_method")
_cache: dict = {}


def enabled() -> bool:
    return os.getenv("HARNESS_AGENT_LEAN", "1") != "0"


def _toml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, list) and all(isinstance(v, (str, int, float, bool)) for v in value):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return None


def lean_config(user_config: dict) -> str:
    lines = ["# 由 harness/loop/agent_env.py 生成：只保留模型设置，不加载插件、skills、MCP"]
    for key in KEEP_KEYS:
        if key in user_config and (value := _toml_value(user_config[key])) is not None:
            lines.append(f"{key} = {value}")
    for name, provider in (user_config.get("model_providers") or {}).items():
        if not isinstance(provider, dict):
            continue
        lines.append(f"\n[model_providers.{name}]")
        for key, value in provider.items():
            if (rendered := _toml_value(value)) is not None:
                lines.append(f"{key} = {rendered}")
    return "\n".join(lines) + "\n"


def codex_home() -> Path | None:
    """准备好精简 CODEX_HOME 并验证能登录；不可用时返回 None（用原配置）。"""
    if "codex" in _cache:
        return _cache["codex"]
    _cache["codex"] = None
    if not enabled():
        return None
    main = Path(os.getenv("CODEX_HOME", Path.home() / ".codex"))
    auth = main / "auth.json"
    if not auth.is_file() or not shutil.which("codex"):
        return None
    try:
        user = tomllib.loads((main / "config.toml").read_text()) if (main / "config.toml").is_file() else {}
    except (OSError, ValueError):
        user = {}
    try:   # 三道题的驱动会同时准备这个目录：写入与建链接都要容忍并发
        LEAN_HOME.mkdir(parents=True, exist_ok=True)
        tmp = LEAN_HOME / f"config.toml.{os.getpid()}"
        tmp.write_text(lean_config(user))
        os.replace(tmp, LEAN_HOME / "config.toml")
        link = LEAN_HOME / "auth.json"
        sync_codex_auth(main)
        if not link.exists() and not link.is_symlink():
            link.symlink_to(auth)
    except FileExistsError:
        pass
    except OSError:
        return None
    try:
        check = subprocess.run(["codex", "login", "status"], env={**os.environ, "CODEX_HOME": str(LEAN_HOME)},
                               capture_output=True, text=True, timeout=30)
        ok = check.returncode == 0 and "not logged in" not in (check.stdout + check.stderr).lower()
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    _cache["codex"] = LEAN_HOME if ok else None
    return _cache["codex"]


def sync_codex_auth(main: Path | None = None) -> None:
    """codex 刷新登录时可能把链接换成普通文件；较新的那份写回 ~/.codex，再恢复成链接。"""
    main = main or Path(os.getenv("CODEX_HOME", Path.home() / ".codex"))
    link, auth = LEAN_HOME / "auth.json", main / "auth.json"
    if link.is_symlink() or not link.is_file():
        return
    try:
        if not auth.is_file() or link.stat().st_mtime > auth.stat().st_mtime:
            shutil.copy2(link, auth)
        link.unlink()
        link.symlink_to(auth)
    except OSError:
        pass


def claude_flags() -> list[str]:
    if "claude" in _cache:
        return _cache["claude"]
    flags: list[str] = []
    if enabled() and shutil.which("claude"):
        try:
            help_text = subprocess.run(["claude", "--help"], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            help_text = ""
        if "--strict-mcp-config" in help_text:
            flags.append("--strict-mcp-config")
        if "--setting-sources" in help_text:
            flags += ["--setting-sources", "project"]
        if "--disable-slash-commands" in help_text:
            flags.append("--disable-slash-commands")
    _cache["claude"] = flags
    return flags


def prepare(cmd: list[str], env: dict) -> tuple[list[str], dict]:
    """在启动 agent 前调用：返回改过的命令与环境变量。"""
    if not cmd or not enabled():
        return cmd, env
    name = Path(cmd[0]).name
    if name == "codex" and (home := codex_home()):
        env = {**env, "CODEX_HOME": str(home)}
    elif name == "claude":
        extra = [flag for flag in claude_flags() if flag not in cmd]
        if extra:
            cmd = [cmd[0], *extra, *cmd[1:]]
    return cmd, env


def finished(cmd: list[str]) -> None:
    if cmd and Path(cmd[0]).name == "codex" and _cache.get("codex"):
        sync_codex_auth()
