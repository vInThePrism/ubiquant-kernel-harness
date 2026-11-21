"""解析 Run 实验室的 stdout（LAB* 行）。"""
from __future__ import annotations

import re
from typing import Any

_LINE = re.compile(r"^(LAB|LAB_ATTR|LAB_ENV|LAB_ERROR|LAB_SKIP|LAB_DONE)\s+(.*)$")
_KV = re.compile(r"(\w+)=('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|\S+)")


def _coerce(v: str) -> Any:
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        return v[1:-1]
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def parse_lab_stdout(text: str) -> list[dict[str, Any]]:
    """每行 LAB* 输出转成 dict，带 kind 字段（lab/attr/env/error/skip/done）。

    LAB_ENV 的 name 可能含空格（如 "NVIDIA H20"）：按 key= 边界切分。
    """
    out: list[dict[str, Any]] = []
    for raw in text.splitlines():
        m = _LINE.match(raw.strip())
        if not m:
            continue
        tag, rest = m.groups()
        rec: dict[str, Any] = {"kind": tag.lower().replace("lab_", "") if tag != "LAB" else "lab"}
        # 以 "key=" 出现的位置切分，值可以含空格
        keys = list(re.finditer(r"(?:^|\s)(\w+)=", rest))
        for i, km in enumerate(keys):
            start = km.end()
            end = keys[i + 1].start() if i + 1 < len(keys) else len(rest)
            rec[km.group(1)] = _coerce(rest[start:end].strip())
        out.append(rec)
    return out


def lab_table(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """{variant: {shape: median_us}}，以及每个变体的总和 '__total__'。"""
    table: dict[str, dict[str, float]] = {}
    for r in records:
        if r.get("kind") == "lab":
            table.setdefault(r["variant"], {})[r["shape"]] = float(r["median_us"])
    for v, row in table.items():
        row["__total__"] = sum(x for k, x in row.items() if k != "__total__")
    return table
