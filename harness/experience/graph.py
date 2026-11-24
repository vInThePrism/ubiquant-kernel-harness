"""Experience graph over every optimization trajectory in this checkout (KOPE-style memory).

Nodes are measured candidates (one per round in archive/rounds.jsonl, across problems, contests,
modes and runs). Edges point parent -> child. Each edge carries the per-case outcome measured in
the SAME measurement scope as its parent, so "16-way KV split: long contexts -20%, short +9%"
survives as a conditional outcome instead of a single faster/slower bit. Siblings (children of
one parent) are the alternative branches already explored from a design point.

Retrieval is: exact filters (language, problem or shared mechanism) -> graph-aware ranking ->
greedy packing into per-section token budgets. Items point at concrete source files; the agent
reads code, not a paraphrase. The foundation model is unchanged.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

SECTIONS = (  # (key, title, share of the token budget); unused budget flows to the next section
    ("lineage", "当前父代的血缘（每一步的实测效果）", 0.25),
    ("siblings", "从当前父代及其祖先出发已经试过、未被保留的分支", 0.25),
    ("conditional", "有条件的经验（部分 shape 变快、部分变慢）", 0.20),
    ("failures", "失败（保留的具体 kernel）", 0.15),
    ("transfer", "其他题目中机制相同的经验", 0.15),
)


@dataclass
class Node:
    key: str                      # "<slug>/<ts>"
    slug: str
    ts: str
    lang: str
    sha: str | None
    parent_sha: str | None
    scope: str | None
    contest: str | None
    mode: str | None
    decision: str
    status: str | None
    change_class: str
    hypothesis: str
    mechanism: str | None
    total_us: float | None
    cases: dict = field(default_factory=dict)        # case -> us
    source: str | None = None                        # archived candidate path (repo-relative)
    failure: str | None = None                       # archive/failures/... when measured as broken
    reason: str | None = None
    tags: set = field(default_factory=set)            # schedule mechanisms
    parent: str | None = None                         # parent node key (resolved)
    delta_total: float | None = None                  # % vs parent, same scope
    delta_cases: dict = field(default_factory=dict)   # case -> % vs parent, same scope

    @property
    def conditional(self) -> bool:
        vals = list(self.delta_cases.values())
        return bool(vals) and min(vals) <= -3 and max(vals) >= 3


def _cases(row) -> dict:
    out = {}
    for c in (row.get("local_cases") or []) + (row.get("cases") or []):
        name = c.get("name") or c.get("case")
        us = c.get("median_us") or c.get("runtime_us")
        if name and isinstance(us, (int, float)) and us > 0:
            out.setdefault(name, float(us))
    return out


def _tags(repo: Path, source: Path, lang: str, cache: dict) -> set:
    if source in cache:
        return cache[source]
    tags = set()
    try:
        from harness.loop.zoo import mechanisms
        from harness.schedule import lower
        _, sch = lower(source.read_text(), lang)
        tags = set(mechanisms(sch)) if sch else set()
    except Exception:  # noqa: BLE001 - archived sources from older harness versions may not lower
        pass
    cache[source] = tags
    return tags


class Graph:
    def __init__(self, nodes: list[Node]):
        self.nodes = {n.key: n for n in nodes}
        self.children = defaultdict(list)
        for n in nodes:
            if n.parent:
                self.children[n.parent].append(n.key)

    def same_design(self, node: Node) -> list[Node]:
        """Every measurement of the same source (e.g. a later run's baseline of an earlier keep)."""
        return [n for n in self.nodes.values() if n.slug == node.slug and n.sha and n.sha == node.sha]

    def lineage(self, key: str, limit: int = 12) -> list[Node]:
        out, seen = [], set()
        while key and key not in seen and len(out) < limit:
            seen.add(key)
            node = self.nodes.get(key)
            if not node:
                break
            out.append(node)
            if node.parent:
                key = node.parent
            else:  # a run's baseline: continue through the earlier measurement that produced this source
                key = next((n.key for n in self.same_design(node) if n.parent and n.key not in seen), None)
        return out

    def branches(self, node: Node) -> list[Node]:
        """Children of this design point in any run."""
        return [self.nodes[k] for m in self.same_design(node) or [node] for k in self.children.get(m.key, [])]

    def by_sha(self, slug: str, sha: str | None) -> Node | None:
        hits = [n for n in self.nodes.values() if n.slug == slug and n.sha == sha]
        return max(hits, key=lambda n: (n.decision == "keep", n.ts)) if hits else None


def build(repo: Path, rounds_path: Path | None = None) -> Graph:
    """Rebuild the graph from the append-only round log (all slugs, contests, modes, runs)."""
    rounds_path = rounds_path or repo / "archive" / "rounds.jsonl"
    rows = [json.loads(l) for l in rounds_path.read_text().splitlines() if l.strip()] if rounds_path.is_file() else []
    cache: dict = {}
    nodes: list[Node] = []
    # candidate sha -> node keys measured in each scope, to resolve parents and same-scope deltas
    measured: dict[tuple, list[Node]] = defaultdict(list)
    for row in rows:
        if not row.get("ts") or not row.get("slug"):
            continue
        lang = row.get("lang", "cuda")
        ext = ".py" if lang == "cute" else ".cu"
        src = repo / "archive" / "candidates" / row["slug"] / (row["ts"] + ext)
        sha = row.get("candidate_sha")
        source = None
        if src.is_file() and (not sha or hashlib.sha256(src.read_bytes()).hexdigest() == sha):
            source = str(src.relative_to(repo))
        node = Node(key=f"{row['slug']}/{row['ts']}", slug=row["slug"], ts=row["ts"], lang=lang, sha=sha,
                    parent_sha=row.get("parent_sha"), scope=row.get("scope"), contest=row.get("contest"),
                    mode=row.get("mode"), decision=row.get("decision", "?"), status=row.get("status"),
                    change_class=row.get("change_class") or "unknown",
                    hypothesis=str(row.get("hypothesis") or "")[:240], mechanism=row.get("mechanism"),
                    total_us=row.get("total_us") if isinstance(row.get("total_us"), (int, float)) else None,
                    cases=_cases(row), source=source, failure=row.get("failure"),
                    reason=str(row.get("reason") or "")[:240] or None,
                    tags=_tags(repo, src, lang, cache) if source else set())
        if node.parent_sha:
            same = [m for m in measured[(node.slug, node.parent_sha)] if m.scope == node.scope]
            parent = (same or measured[(node.slug, node.parent_sha)] or [None])[-1]
            if parent:
                node.parent = parent.key
                if parent.scope == node.scope and node.status and str(node.status).upper() == "ACCEPTED":
                    if parent.total_us and node.total_us:
                        node.delta_total = 100 * (node.total_us - parent.total_us) / parent.total_us
                    node.delta_cases = {c: 100 * (us - parent.cases[c]) / parent.cases[c]
                                        for c, us in node.cases.items() if parent.cases.get(c)}
        if node.sha and (node.decision == "keep" or node.change_class == "baseline" or node.total_us):
            measured[(node.slug, node.sha)].append(node)
        nodes.append(node)
    return Graph(nodes)


# ----------------------------------------------------------------------------- retrieval

def tokens(text: str) -> int:
    """Rough token count for mixed Chinese/English/code (≈ UTF-8 bytes / 3.2)."""
    return math.ceil(len(text.encode()) / 3.2)


def describe(node: Node, *, with_cases: bool = True) -> str:
    if node.failure:
        outcome = f"失败 {node.status}"
    elif node.decision == "invalid":
        outcome = f"无效 {node.status or ''} {node.reason or ''}".strip()
    elif node.delta_total is not None:
        outcome = f"{node.decision} {node.delta_total:+.1f}%"
    else:
        outcome = f"{node.decision} {node.total_us or '?'}us"
    line = f"- [{outcome}] {node.key} {node.change_class}: {node.hypothesis[:140]}"
    if with_cases and node.delta_cases:
        parts = sorted(node.delta_cases.items(), key=lambda kv: kv[1])
        shown = parts[:3] + parts[-2:] if len(parts) > 5 else parts
        line += "\n    分 shape: " + " ".join(f"{c}:{d:+.0f}%" for c, d in dict(shown).items())
    src = node.failure or node.source
    if src:
        line += f"\n    源码: {src}"
    return line


def _score(n: Node, slug: str, tags: set, now_rank: dict) -> float:
    s = 3.0 if n.slug == slug else 2.0 * len(tags & n.tags) / max(1, len(tags | n.tags))
    if n.decision == "keep" and n.delta_total is not None:
        s += min(3.0, -n.delta_total / 5)            # bigger wins are more informative
    if n.failure:
        s += 1.5
    if n.conditional:
        s += 1.5
    if n.delta_total is not None and n.delta_total > 10:
        s += 0.5                                       # clear regressions prevent repeats
    return s + 1.0 * now_rank.get(n.key, 0)           # recency in [0, 1]


def retrieve(graph: Graph, *, slug: str, lang: str, parent_sha: str | None, tags: set, budget: int = 1800) -> str:
    """Experience text for the next round, packed into `budget` tokens by section."""
    pool = [n for n in graph.nodes.values() if n.lang == lang and n.change_class != "baseline"
            and (n.slug == slug or tags & n.tags)]
    if not pool:
        return ""
    order = sorted(pool, key=lambda n: n.ts)
    now_rank = {n.key: i / max(1, len(order) - 1) for i, n in enumerate(order)}
    anchor = graph.by_sha(slug, parent_sha)
    lineage = [n for n in (graph.lineage(anchor.key) if anchor else []) if n.change_class != "baseline"]
    siblings = graph.branches(anchor) if anchor else []
    for ancestor in lineage + [n for n in (graph.lineage(anchor.key) if anchor else []) if n.change_class == "baseline"]:
        siblings += [b for b in graph.branches(ancestor) if b.key not in {x.key for x in siblings}]
    picked: set[str] = {n.key for n in lineage}
    rank = lambda xs: sorted(xs, key=lambda n: -_score(n, slug, tags, now_rank))  # noqa: E731
    candidates = {
        "lineage": lineage,
        "siblings": rank(n for n in siblings if n.key not in picked and n.decision != "keep"),
        "conditional": rank(n for n in pool if n.conditional and n.slug == slug),
        "failures": rank(n for n in pool if n.failure),
        "transfer": rank(n for n in pool if n.slug != slug and (n.decision == "keep" or n.conditional)),
    }
    out, carry, seen_hyp = [], 0, set()
    for key, title, share in SECTIONS:
        room = int(budget * share) + carry
        lines = []
        for n in candidates[key]:
            if key != "lineage" and (n.key in picked or (n.slug, n.change_class, n.hypothesis[:60]) in seen_hyp):
                continue
            text = describe(n)
            if tokens(text) > room:
                continue
            lines.append(text)
            room -= tokens(text)
            picked.add(n.key)
            seen_hyp.add((n.slug, n.change_class, n.hypothesis[:60]))
        carry = room
        if lines:
            out.append(f"### {title}\n" + "\n".join(lines))
    if not out:
        return ""
    head = (f"## 经验图检索（{len(graph.nodes)} 个已测节点，预算 {budget} tokens；百分比相对各自父代、同一测量口径）\n"
            "这些是实测记录，不是结论：读源码和分 shape 结果，自己判断在当前设计下是否成立。")
    return head + "\n" + "\n\n".join(out)
