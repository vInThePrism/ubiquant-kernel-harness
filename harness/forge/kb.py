"""Retrieve ForgeKernel's hardware-mechanism KB (vendor/forgekernel/hw_kb/cutedsl/sm90) for the
cold context tier: entries are matched lexically against the current state (schedule mechanisms,
profiler diagnosis, the next milestone decision, recent thought ids) and injected as pointers
(title + purpose line + path). Entries were GPU-probe certified on ForgeKernel's H100; on H20 they
are unverified until this repo's probe re-certifies them, and the injected text says so.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

from . import REPO, VENDOR

KB_DIR = VENDOR / "hw_kb" / "cutedsl" / "sm90"
STOP = set("the a an of to and or in on for with by is are be this that it as at from into its one two not no "
           "how when what which only same per use used using via each other than more less".split())
SYNONYMS = {"tma": "tma cp.async.bulk tensor", "pipeline": "pipeline mbarrier stage ring producer consumer",
            "warp-specialized": "warp specialization producer consumer setmaxnreg role",
            "setmaxnreg": "setmaxnreg register budget", "named-barrier": "named barrier bar.sync",
            "memory": "dram bandwidth gmem load coalesce", "latency": "latency stall wait issue",
            "compute": "wgmma mma tensor", "cp_async": "cp.async ldgsts"}


@dataclass(frozen=True)
class Entry:
    path: str
    title: str
    purpose: str
    words: frozenset


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9_.]{2,}", text.lower()) if w not in STOP}


@lru_cache(maxsize=1)
def index() -> tuple[Entry, ...]:
    out = []
    for p in sorted(KB_DIR.glob("*.md")):
        if p.name in ("index.md", "README.md", "TEMPLATE.md"):
            continue
        text = p.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip() if text else p.stem
        purpose = ""
        m = re.search(r"(?ms)^## Purpose\s*\n+(.+?)(?:\n\n|\n##)", text)
        if m:
            purpose = re.sub(r"\s+", " ", m.group(1)).strip()[:220]
        trig = re.search(r"(?ms)^## When needed[^\n]*\n(.+?)(?:\n##|\Z)", text)
        words = _words(p.stem.replace("_", " ") + " " + title + " " + purpose + " " + (trig.group(1) if trig else ""))
        out.append(Entry(str(p.relative_to(REPO)), title[:160], purpose, frozenset(words)))
    return tuple(out)


def query_terms(*parts) -> set[str]:
    text = " ".join(str(p) for p in parts if p)
    for k, v in SYNONYMS.items():
        if k in text.lower():
            text += " " + v
    return _words(text.replace("_", " ").replace("-", " "))


def retrieve(terms: set[str], budget_tokens: int, *, limit: int = 6) -> tuple[str, list[str]]:
    from harness.experience import tokens
    scored = sorted(((len(e.words & terms) + 2 * len(set(e.path.rsplit("/", 1)[-1][:-3].split("_")) & terms), e)
                     for e in index()), key=lambda x: -x[0])
    lines, cited = [], []
    head = ("### 硬件机制知识库（ForgeKernel hw_kb/cutedsl/sm90；在其 H100 上 GPU 探针认证，H20 上未复核；"
            "CuTe DSL 写法，机制适用于 CUDA）")
    room = budget_tokens - tokens(head)
    for score, e in scored:
        if score < 2 or len(lines) >= limit:
            break
        t = f"- {e.title}\n    {e.purpose}\n    条目: {e.path}"
        if tokens(t) <= room:
            lines.append(t); cited.append(e.path); room -= tokens(t)
    return (head + "\n" + "\n".join(lines), cited) if lines else ("", [])
