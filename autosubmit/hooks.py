"""读取 hooks.toml，把占位符换成实际值。稳定层从不 import 实现层代码。"""
from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path

HOOKS = Path(os.environ.get("AUTOSUBMIT_HOOKS", Path(__file__).with_name("hooks.toml")))


def command(name: str, **values) -> list[str] | None:
    try:
        tpl = tomllib.loads(HOOKS.read_text())[name]
    except (OSError, KeyError):
        return None
    values = {"python": sys.executable, **{k: "" if v is None else str(v) for k, v in values.items()}}
    out = []
    for arg in tpl:
        optional = arg.startswith("?")
        arg = arg.removeprefix("?")
        try:
            filled = arg.format(**values)
        except KeyError as e:
            raise SystemExit(f"hooks.toml 的 {name} 用了未知占位符 {e}")
        if optional and any(f"{{{k}}}" in arg and not values.get(k) for k in values):
            continue
        out.append(filled)
    return out
