"""诊断复盘的记忆：哪些处方在哪个用例上已被证伪、哪些是有效机制，以及写法库的硬件指纹。

- `scratch/diag_memory.json`：{"dead": {用例名: [处方 id]}, "worked": [{case, prescription, details}]}
  “指标按预测变了但没变快” → 该用例不再推荐同一处方（瓶颈不在这里）。
- `diagnosis_log.md`：每次复盘一行，指向具体候选文件（TIRx：保存具体 kernel，不存 agent 写的总结）。
- `fingerprints.md`：冠军与写法库每个版本在目标用例上的 ncu 指纹（ForgeKernel：分析“它为什么快”的硬件行为）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path


def _path(problem_dir: Path) -> Path:
    return Path(problem_dir) / "scratch" / "diag_memory.json"


def load(problem_dir: Path) -> dict:
    try:
        data = json.loads(_path(problem_dir).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def dead_for(problem_dir: Path, case_name: str | None) -> set:
    if not case_name:
        return set()
    return set(load(problem_dir).get("dead", {}).get(case_name, []))


def record(problem_dir: Path, reflection: dict, candidate: str | None = None) -> None:
    """把一次自动复盘写进记忆和日志。"""
    if not reflection:
        return
    data = load(problem_dir)
    case, pid = reflection.get("case"), reflection.get("prescription")
    if reflection["verdict"] == "wrong_bottleneck" and case and pid:
        dead = data.setdefault("dead", {}).setdefault(case, [])
        if pid not in dead:
            dead.append(pid)
    if reflection["verdict"] == "effective" and pid:
        data.setdefault("worked", []).append({"case": case, "prescription": pid, "details": reflection["details"]})
        data["worked"] = data["worked"][-30:]
    path = _path(problem_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    log = Path(problem_dir) / "diagnosis_log.md"
    line = (f"- {time.strftime('%m-%d %H:%M')} {case or ''} {pid or '（未写处方）'} → {reflection['label']}；"
            + "；".join(reflection["details"]) + (f" · {candidate}" if candidate else ""))
    with log.open("a") as fh:
        fh.write(line + "\n")


def memory_text(problem_dir: Path, limit: int = 6) -> str:
    """给 prompt 的几行：最近的复盘结论 + 每个用例已证伪的处方。"""
    lines = []
    log = Path(problem_dir) / "diagnosis_log.md"
    try:
        tail = [l for l in log.read_text().splitlines() if l.startswith("- ")][-limit:]
    except OSError:
        tail = []
    dead = load(problem_dir).get("dead", {})
    if not tail and not dead:
        return ""
    lines.append("\n## 诊断复盘记录（驱动根据 ncu 前后对比自动生成）")
    lines.extend(tail)
    for case, ids in dead.items():
        lines.append(f"- {case}：已证伪（指标变了但没变快），不要再选 {', '.join(ids)}")
    return "\n".join(lines) + "\n"


def fingerprint_line(fp: dict, label: str) -> str:
    from harness.profile.memdiag import fmt_metric
    keys = ["time_us", "overfetch", "dram_pct", "occ", "regs", "waves", "l2_hit", "long_sb"]
    parts = [fmt_metric(k, fp[k]) for k in keys if fp.get(k) is not None]
    return f"- {label} · {fp.get('case') or ''}：" + "，".join(parts)


def append_fingerprint(problem_dir: Path, fp: dict | None, label: str) -> None:
    if not fp:
        return
    path = Path(problem_dir) / "fingerprints.md"
    if not path.exists():
        path.write_text("# 硬件指纹（ncu，目标用例）\n每个写法在同一用例上的多搬比例、DRAM 吞吐、占用率等。"
                        "比较“为什么快”，而不只是比耗时。\n\n")
    with path.open("a") as fh:
        fh.write(fingerprint_line(fp, label) + "\n")
