"""ncu 自带的诊断规则与源码热点（纯文本解析，零 token）。

- 规则：`ncu -i REP --page details` 的正文里每个 section 末尾有 OPT/WRN/INF 行，2023.2 起 OPT 行带
  "Est. Speedup: X%" 或 "Est. Local/Global Speedup: X%"（NVIDIA 官方给出的“解决这个问题大约能快多少”）。
- 热点：`ncu -i REP --page source --csv --print-source cuda` 按源码行给出 warp stall 采样数（需 -lineinfo 编译）。

ncu 各版本的排版略有不同，这里只依赖少数稳定特征；解析不出来就返回空表，不报错。
"""
from __future__ import annotations

import csv
import io
import re

KIND = re.compile(r"^\s*(OPT|WRN|INF)\s+(.*)$")
SPEEDUP = re.compile(r"Est\.\s*(?:Local\s+|Global\s+)?Speedup:\s*([\d.]+)\s*%", re.I)
SECTION = re.compile(r"^\s*Section:\s*(.+?)\s*$")
KERNEL_HEADER = re.compile(r"^\s{0,3}\S.*\(\d+,\s*\d+,\s*\d+\)x\(\d+,\s*\d+,\s*\d+\)")

# 规则文本 → 与 memdiag 同一套瓶颈类别（用于“两路诊断是否一致”）
RULE_CATEGORY = (
    ("traffic", r"uncoalesced|sector|excessive|bytes per (?:request|sector)|global (?:load|store) access|L1TEX.*transfer"),
    ("resource", r"register|shared memory|occupancy.*limit|theoretical occupancy|spill|local memory"),
    ("parallelism", r"grid|wave|tail|blocks? (?:per|than)|load imbalance|number of (?:blocks|warps)|SM.*idle|achieved occupancy"),
    ("latency", r"scoreboard|latency|stall|eligible|issue slot|memory dependency|L2.*latency"),
    ("at_limit", r"DRAM.*(?:saturat|peak|close)|memory bandwidth.*(?:saturat|close)"),
    ("compute", r"pipe|FMA|tensor|compute throughput|instruction"),
)


def rule_category(text: str) -> str:
    for name, pattern in RULE_CATEGORY:
        if re.search(pattern, text, re.I):
            return name
    return "other"


def parse_rules(text: str) -> list[list[dict]]:
    """返回按 kernel 启动顺序分组的规则列表；每条 {kind, section, speedup, text, category}。"""
    kernels: list[list[dict]] = []
    current: dict | None = None
    section = ""
    for raw in (text or "").splitlines():
        line = raw.rstrip()
        if not line.strip():
            current = None
            continue
        if KERNEL_HEADER.match(line) and "Section:" not in line:
            kernels.append([])
            current, section = None, ""
            continue
        if m := SECTION.match(line):
            section, current = m[1], None
            continue
        if set(line.strip()) <= {"-", " "}:
            current = None
            continue
        if m := KIND.match(line):
            if not kernels:
                kernels.append([])
            current = {"kind": m[1], "section": section, "speedup": None, "text": ""}
            kernels[-1].append(current)
            body = m[2]
            if s := SPEEDUP.search(body):
                current["speedup"] = float(s[1])
                body = SPEEDUP.sub("", body)
            current["text"] = body.strip()
            continue
        if current is not None and raw.startswith(" "):
            s = SPEEDUP.search(line)
            if s and current["speedup"] is None:
                current["speedup"] = float(s[1])
            piece = SPEEDUP.sub("", line).strip()
            if piece:
                current["text"] = (current["text"] + " " + piece).strip()
    for rules in kernels:
        for rule in rules:
            rule["text"] = re.sub(r"\s+", " ", rule["text"])[:400]
            rule["category"] = rule_category(rule["text"])
    return kernels


def top_rules(rules: list[dict], n: int = 3) -> list[dict]:
    """OPT 优先，按预计加速降序；没有加速估计的排在后面。"""
    opt = [r for r in rules if r["kind"] in ("OPT", "WRN")]
    return sorted(opt, key=lambda r: (r["kind"] != "OPT", -(r["speedup"] or 0)))[:n]


def parse_source_hotspots(text: str, n: int = 3) -> list[dict]:
    """source 页 CSV → stall 采样最多的源码行：[{line, source, share}]。列名按包含关系匹配。"""
    rows = [l for l in (text or "").splitlines() if l.startswith('"')]
    if len(rows) < 2:
        return []
    table = list(csv.reader(io.StringIO("\n".join(rows))))
    header = None
    for i, row in enumerate(table):
        if any("Source" == c.strip() or c.strip().startswith("Source") for c in row) and any(
                "Warp Stall Sampling" in c for c in row):
            header = i
            break
    if header is None:
        return []
    names = table[header]

    def col(*keys):
        for key in keys:
            for j, name in enumerate(names):
                if key in name:
                    return j
        return None

    c_line = col("# Line", "Line", "# Address", "Address")
    c_src = col("Source")
    c_all = col("Warp Stall Sampling (All", "Warp Stall Sampling")
    if c_src is None or c_all is None:
        return []
    out = []
    for row in table[header + 1:]:
        if len(row) <= max(c_src, c_all):
            continue
        try:
            samples = float(row[c_all].replace(",", "") or 0)
        except ValueError:
            continue
        if samples <= 0:
            continue
        line = row[c_line].strip() if c_line is not None and c_line < len(row) else ""
        out.append({"line": line, "source": row[c_src].strip()[:120], "samples": samples})
    total = sum(r["samples"] for r in out) or 1.0
    for r in out:
        r["share"] = round(100 * r["samples"] / total, 1)
    return sorted(out, key=lambda r: -r["samples"])[:n]
