"""参数扫描：agent 在常量定义行尾标 `@sweep v1,v2,...`，驱动在远程 H20 上一次编译、测完所有组合，取最快的写回。

标记写法（同一行里最后一个字面量就是当前值）：
    #define COLS 64                 // @sweep 32,64,128
    constexpr int kRowGroups = 8;   // @sweep 4,8,16
    PACK = 4                        # @sweep 1,2,4        （CuTe DSL）

扫描结束后标记改写成 `swept a,b,c -> 最优`，下一轮不会重复扫；想再扫就重新写 @sweep。
组合数不超过 HARNESS_SWEEP_MAX（默认 24）时扫全组合；超过时逐个参数单独扫（其余取当前值），
再把各参数的最优值合起来补测一次。
"""
from __future__ import annotations

import itertools
import os
import re

MARK = re.compile(r"(?P<comment>//|#)\s*@sweep\s+(?P<values>[^\n]+?)\s*$")
LITERAL = re.compile(r"(?<![\w.])[-+]?(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)[uUlLfF]*|\b(?:true|false|True|False)\b")
NAME = re.compile(r"#\s*define\s+(\w+)|(\w+)\s*(?:\{|=)")


def max_variants() -> int:
    return max(2, int(os.getenv("HARNESS_SWEEP_MAX", "24")))


def parse(text: str) -> list[dict]:
    knobs = []
    for index, line in enumerate(text.splitlines()):
        mark = MARK.search(line)
        if not mark:
            continue
        code = line[:mark.start()]
        literals = list(LITERAL.finditer(code))
        values = [v.strip() for v in mark["values"].split(",") if v.strip()]
        if not literals or len(values) < 2:
            raise ValueError(f"line {index + 1}: @sweep 需要至少两个取值，且行内要有一个当前值字面量")
        if any(not LITERAL.fullmatch(v) for v in values):
            raise ValueError(f"line {index + 1}: @sweep 的取值只能是数字或 true/false")
        current = literals[-1]
        named = NAME.search(code)
        name = (named[1] or named[2]) if named else f"line{index + 1}"
        knobs.append(dict(line=index, name=name, current=current[0], span=current.span(), values=values))
    if len({k["name"] for k in knobs}) != len(knobs):
        raise ValueError("同名参数出现了多次 @sweep")
    return knobs


def render(text: str, knobs: list[dict], assignment: dict[str, str], finalize: bool = False) -> str:
    lines = text.splitlines(keepends=True)
    for knob in knobs:
        line = lines[knob["line"]]
        ending = line[len(line.rstrip("\r\n")):]
        line = line[:len(line) - len(ending)]
        start, end = knob["span"]
        value = assignment.get(knob["name"], knob["current"])
        line = line[:start] + value + line[end:]
        if finalize:
            line = MARK.sub(lambda m: f"{m['comment']} swept {','.join(knob['values'])} -> {value}", line)
        lines[knob["line"]] = line + ending
    return "".join(lines)


def plan(knobs: list[dict]) -> tuple[list[dict[str, str]], bool]:
    """返回 (要测的取值组合, 是否是全组合)。当前值组合总在第一个。"""
    current = {k["name"]: k["current"] for k in knobs}
    full = 1
    for knob in knobs:
        full *= len(knob["values"])
    if full <= max_variants():
        grid = [dict(zip([k["name"] for k in knobs], combo))
                for combo in itertools.product(*[k["values"] for k in knobs])]
    else:
        # 逐个参数单独扫（其余取当前值）：组合数是各参数取值数之和，不再截断。
        grid = [current] + [{**current, k["name"]: v} for k in knobs for v in k["values"] if v != k["current"]]
    unique = []
    for item in [current] + grid:
        if item not in unique:
            unique.append(item)
    return unique, full <= max_variants()


def label(assignment: dict[str, str]) -> str:
    return ",".join(f"{k}={v}" for k, v in assignment.items())


def summarize(rows: list[dict], case_label: str) -> str:
    ok = sorted((r for r in rows if r.get("us")), key=lambda r: r["us"])
    failed = [r for r in rows if not r.get("us")]
    lines = [f"参数扫描（{case_label}，{len(rows)} 个组合，{len(failed)} 个失败）："]
    for row in ok[:6]:
        lines.append(f"  {row['label']}: {row['us']:.2f} μs" + ("  ← 采用" if row.get("chosen") else ""))
    for row in failed[:3]:
        lines.append(f"  {row['label']}: {row.get('status')} {str(row.get('reason') or '')[:160]}")
    if ok and len(ok) > 1:
        lines.append(f"  最快/最慢 = {ok[0]['us']:.2f}/{ok[-1]['us']:.2f} μs：差距小说明瓶颈不在这些参数上")
    return "\n".join(lines)
