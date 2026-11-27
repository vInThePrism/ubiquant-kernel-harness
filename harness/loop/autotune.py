"""零 token 自动调参：只用 H20，不调用任何 agent。

冠军源码里经过参数扫描的常量会留下注释 `// swept 2,3,4 -> 4`（CuTe 用 `#`）。如果最优值落在扫过范围的边上，
说明真正的最优可能在范围外：这里自动把范围往外扩一步（2 的幂就乘/除 2，否则按原步长），
在 H20 上扫一遍；扫出更快的取值就走正常流程（A 轨门槛 → 平台 Run → Submit）。

什么时候跑：
- 每轮 agent 开始前，冠军有可外扩的参数就先跑一轮（不花 token）；
- agent 额度用完、只能等的时候，把能外扩的都扩完再暂停。
每个参数试过的值记在 problems/<slug>/scratch/autotune.json（按冠军源码哈希），不会重复扫。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SWEPT = re.compile(r"(?P<comment>//|#)\s*swept\s+(?P<values>[^\n]+?)\s*->\s*(?P<best>\S+)\s*$")
MAX_VALUE = 4096
MAX_TRIED = 8


def _number(text: str):
    try:
        return int(text, 0)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return None


def knobs(text: str) -> list[dict]:
    """冠军里带 swept 注释的参数：名字、当前值、试过的值。"""
    from .sweep import LITERAL, NAME
    found = []
    for index, line in enumerate(text.splitlines()):
        mark = SWEPT.search(line)
        if not mark:
            continue
        code = line[:mark.start()]
        literals = list(LITERAL.finditer(code))
        if not literals:
            continue
        named = NAME.search(code)
        tried = [v.strip() for v in mark["values"].split(",") if v.strip()]
        found.append(dict(line=index, name=(named[1] or named[2]) if named else f"line{index + 1}",
                          current=literals[-1][0], tried=tried, comment=mark["comment"]))
    return found


def extend(current: str, tried: list[str]) -> list[str]:
    """最优值在已试范围的边上时，往外再扩一步。内点最优、非数值、超出范围都返回 []。"""
    value = _number(current)
    numbers = sorted({n for n in map(_number, tried) if n is not None} | ({value} if value is not None else set()))
    if value is None or len(numbers) < 2 or len(tried) >= MAX_TRIED:
        return []
    is_int = isinstance(value, int)
    powers = is_int and all(n > 0 and n & (n - 1) == 0 for n in numbers)
    out = []
    if value == numbers[-1]:
        step = value * 2 if powers else value + (numbers[-1] - numbers[-2])
        if step <= MAX_VALUE:
            out.append(step)
    if value == numbers[0]:
        step = value // 2 if powers else value - (numbers[1] - numbers[0])
        if step >= (1 if is_int else 0) and step != value:
            out.append(step)
    return [str(int(v)) if is_int else repr(v) for v in out if str(v) not in tried]


def memory_path(cfg) -> Path:
    return cfg.dir / "scratch" / "autotune.json"


def load_memory(cfg, champion_sha: str) -> dict:
    try:
        data = json.loads(memory_path(cfg).read_text())
    except (OSError, ValueError):
        return {}
    return data.get(champion_sha, {})


def save_memory(cfg, champion_sha: str, tried: dict) -> None:
    path = memory_path(cfg)
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = {}
    data[champion_sha] = tried
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))


def plan(cfg, champion: Path) -> tuple[str, dict] | None:
    """返回 (带 @sweep 标记的源码, 本次各参数要试的新值)；没有可外扩的参数返回 None。"""
    text = champion.read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()
    memory = load_memory(cfg, sha)
    lines = text.splitlines(keepends=True)
    new_values = {}
    for knob in knobs(text):
        tried = sorted(set(knob["tried"]) | set(memory.get(knob["name"], [])), key=lambda v: _number(v) or 0)
        values = extend(knob["current"], tried)
        if not values:
            continue
        new_values[knob["name"]] = values
        line = lines[knob["line"]]
        ending = line[len(line.rstrip("\r\n")):]
        body = SWEPT.sub(f"{knob['comment']} @sweep {','.join([knob['current'], *values])}", line[:len(line) - len(ending)])
        lines[knob["line"]] = body + ending
    if not new_values:
        return None
    return "".join(lines), new_values


def remember(cfg, champion: Path, new_values: dict) -> None:
    text = champion.read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()
    memory = load_memory(cfg, sha)
    for knob in knobs(text):
        if knob["name"] in new_values:
            memory[knob["name"]] = sorted(set(knob["tried"]) | set(memory.get(knob["name"], []))
                                          | set(new_values[knob["name"]]), key=lambda v: _number(v) or 0)
    save_memory(cfg, sha, memory)
