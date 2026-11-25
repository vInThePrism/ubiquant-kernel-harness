"""Decision-to-Outcome Experience Graph and Active Context Management and Injection, following
KOPE (Chen et al., arXiv 2608.25570).

Graph. Nodes are Cases (cases.py). An edge (u, v) means attempt v began from the optimization state
of u (one prev_case_id per Case, so the graph is a forest). Edges record lineage, not causal effect.

Ranking. r_v = a_v / a_prev(v) (1 for a root or a nonpositive predecessor), and the discounted
downstream outcome score d(v) = w_self * r_v + w_succ * gamma * sum_{u in succ(v)} d(u), with
w_self = w_succ = 0.5, gamma = 0.7; a terminal Case reduces to its own step ratio. Within each
outcome-label bucket, d(v) * c_v orders Cases of similar relevance. It is a retrieval heuristic,
not an estimate of causal contribution.

Retrieval. A relevance pool from exact filters (operator, optimization layer, thought identifier,
outcome label). KOPE adds semantic search over Journals/digests for cross-task transfer; this repo
has no embedding index, so transfer uses lexical matches on schedule mechanisms and profiler
diagnosis instead (stated in the injected text).

Assembly. B_k = max(0, W - S - G - R). A prompt is feasible only if the hot payload H <= B_k. The
assembler reserves H, admits at most Q_w of graph-ranked warm experience, then at most Q_c of cold
material in the remaining capacity. The query is rebuilt every round from the incumbent, its latest
diagnosis and the current target.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .cases import Case, cases_from_rounds, load_all

W_SELF = W_SUCC = 0.5
GAMMA = 0.7
# Warm buckets are interleaved in this order so successes and each failure mode all get room.
BUCKETS = ("effective", "negative", "incorrect", "partial", "ineffective", "invalid")


@dataclass
class Budget:
    window: int = 200_000          # W: model context window
    system: int = 16_000           # S: agent system prompt + tool schemas
    generation: int = 32_000       # G: generation allowance
    recency: int = 24_000          # R: reserve for the agent's own reads, tool output and recent turns
    warm_cap: int = 3_000          # Q_w
    cold_cap: int = 1_200          # Q_c

    def knowledge(self) -> int:
        return max(0, self.window - self.system - self.generation - self.recency)


def tokens(text: str) -> int:
    """Rough token count for mixed Chinese/English/code (≈ UTF-8 bytes / 3.2)."""
    return math.ceil(len(text.encode()) / 3.2)


class Graph:
    def __init__(self, cases: list[Case]):
        self.nodes = {c.case_id: c for c in cases}
        self.children: dict[str, list[str]] = defaultdict(list)
        for c in cases:
            if c.prev_case_id in self.nodes:
                self.children[c.prev_case_id].append(c.case_id)
        self._d: dict[str, float] = {}

    def d(self, key: str) -> float:
        """Discounted downstream outcome score (memoized; the graph is a forest)."""
        if key in self._d:
            return self._d[key]
        c = self.nodes[key]
        r = c.step_ratio if c.step_ratio is not None and c.step_ratio > 0 else (0.0 if c.correct is False else 1.0)
        succ = self.children.get(key, [])
        val = r if not succ else W_SELF * r + W_SUCC * GAMMA * sum(self.d(u) for u in succ)
        self._d[key] = val
        return val

    def lineage(self, key: str | None, limit: int = 12) -> list[Case]:
        out = []
        while key in self.nodes and len(out) < limit:
            out.append(self.nodes[key])
            key = self.nodes[key].prev_case_id
        return out

    def incumbent(self, operator: str, sha: str | None) -> Case | None:
        """Latest Case whose code is the current solution (a keep or a run's baseline)."""
        hits = [c for c in self.nodes.values() if c.operator == operator and sha and c.code_sha == sha]
        return max(hits, key=lambda c: c.ts) if hits else None


def build(repo: Path, rounds_path: Path | None = None) -> Graph:
    """Cases are the source of truth; without Case files (older archives) they are rebuilt from rounds."""
    cases = load_all(repo)
    if not cases:
        rounds_path = rounds_path or repo / "archive" / "rounds.jsonl"
        rows = [json.loads(l) for l in rounds_path.read_text().splitlines() if l.strip()] if rounds_path.is_file() else []
        cases = cases_from_rounds(repo, rows)
    return Graph(cases)


# ------------------------------------------------------------------------------- render

def describe(g: Graph, c: Case) -> str:
    """Compact Case fields + before/after transformation (+ per-shape ratios, this repo's extension)."""
    label = c.outcome + (f" r={c.step_ratio:.3f}" if c.step_ratio is not None and c.correct else "")
    line = (f"- [{label} d={g.d(c.case_id):.2f} c={c.confidence:.1f}] {c.case_id} {c.layer}/{c.thought_id}: "
            f"{c.thought[:150]}")
    if c.case_speedups:
        parts = sorted(c.case_speedups.items(), key=lambda kv: kv[1])
        shown = dict(parts[:3] + parts[-2:]) if len(parts) > 5 else dict(parts)
        line += "\n    分 shape r: " + " ".join(f"{k}={v:.2f}" for k, v in shown.items())
    if c.outcome in ("incorrect", "invalid") and c.feedback.get("reason"):
        line += f"\n    反馈: {c.feedback['reason'][:160]}"
    if c.failure or c.code_after:
        line += f"\n    源码: {c.failure or c.code_after}" + (f"  (父代 {c.code_before})" if c.code_before else "")
    return line


# ---------------------------------------------------------------------------- retrieval

def _relevance(c: Case, *, operator: str, near: set, thoughts: set, layers: set, diagnosis: set) -> int:
    """Exact-filter tiers: 3 = branch from the current state or its lineage; 2 = same operator and
    (same thought id | same layer | decided from the same diagnosis); 1 = same operator."""
    if c.operator != operator:
        return 0
    if c.prev_case_id in near:
        return 3
    return 2 if (c.thought_id in thoughts or c.layer in layers or set(c.diagnosis) & diagnosis) else 1


def retrieve(g: Graph, *, operator: str, lang: str, incumbent_sha: str | None, tags: set,
             hot_tokens: int, budget: Budget, target_case: str | None = None) -> dict:
    """Assemble warm (graph-ranked, same operator) and cold (cross-operator transfer) experience."""
    kb = budget.knowledge()
    report = dict(B_k=kb, H=hot_tokens, feasible=hot_tokens <= kb, warm_tokens=0, cold_tokens=0, text="", cited=[])
    if not report["feasible"]:
        return report
    inc = g.incumbent(operator, incumbent_sha)
    lineage = g.lineage(inc.case_id) if inc else []
    near = {c.case_id for c in lineage}
    for c in lineage:   # the same design measured again in a later run is the same state
        near |= {x.case_id for x in g.nodes.values() if x.code_sha and x.code_sha == c.code_sha}
    diagnosis = set(inc.diagnosis) if inc else set()
    thoughts = {c.thought_id for c in lineage}
    layers = {c.layer for c in lineage if c.layer not in ("baseline", "other")}
    rel = {k: _relevance(c, operator=operator, near=near, thoughts=thoughts, layers=layers, diagnosis=diagnosis)
           for k, c in g.nodes.items() if c.lang == lang and c.layer != "baseline"}

    # warm: the incumbent's lineage first (state history), then outcome buckets interleaved,
    # each ordered by (relevance tier, covers target shape, d(v) * c_v)
    cap = min(budget.warm_cap, kb - hot_tokens)
    room = cap
    warm, picked = [], set()
    for c in reversed(lineage):
        if c.layer == "baseline":
            continue
        t = describe(g, c)
        if tokens(t) <= room:
            warm.append(("lineage", t)); room -= tokens(t); picked.add(c.case_id)
    covers = {k: int(bool(target_case) and target_case in g.nodes[k].case_speedups) for k in rel}
    queues = {b: sorted((k for k, r in rel.items() if r > 0 and g.nodes[k].outcome == b and k not in picked),
                        key=lambda k: (-rel[k], -covers[k], -g.d(k) * g.nodes[k].confidence)) for b in BUCKETS}
    progress = True
    while progress and room > 0:
        progress = False
        for b in BUCKETS:
            while queues[b]:
                k = queues[b].pop(0)
                t = describe(g, g.nodes[k])
                if tokens(t) <= room:
                    warm.append((b, t)); room -= tokens(t); picked.add(k); progress = True
                    break
    report["warm_tokens"] = cap - room

    # cold: other operators sharing a schedule mechanism or a diagnosis (lexical stand-in for KOPE's
    # semantic transfer); only clearly informative outcomes
    cap = min(budget.cold_cap, kb - hot_tokens - report["warm_tokens"])
    room = cap
    cold = []
    pool = [c for c in g.nodes.values() if c.lang == lang and c.operator != operator and c.layer != "baseline"
            and (set(c.tags) & tags or set(c.diagnosis) & diagnosis)
            and c.outcome in ("effective", "negative", "incorrect")]
    for c in sorted(pool, key=lambda c: -g.d(c.case_id) * c.confidence):
        t = describe(g, c)
        if tokens(t) <= room:
            cold.append(t); room -= tokens(t)
    report["cold_tokens"] = cap - room

    if not warm and not cold:
        return report
    parts = [f"## 经验图检索（KOPE：{len(g.nodes)} 个 Case；warm {report['warm_tokens']}/{budget.warm_cap}，"
             f"cold {report['cold_tokens']}/{budget.cold_cap} tokens）",
             "r = 相对前驱的加速比；d = 下游折扣得分（检索启发式，不是因果贡献）；c = 测量置信度。"
             "这些是实测记录：读源码与分 shape 结果再判断是否适用于当前设计。"]
    titles = {"lineage": "当前 incumbent 的血缘", "effective": "有效的决策", "negative": "明显变慢的决策",
              "incorrect": "算错的尝试（失败证据）", "partial": "小幅提升", "ineffective": "无效的决策",
              "invalid": "编译/规则未通过"}
    by = defaultdict(list)
    for b, t in warm:
        by[b].append(t)
    for b in ("lineage",) + BUCKETS:
        if by[b]:
            parts.append(f"### {titles[b]}\n" + "\n".join(by[b]))
    if cold:
        parts.append("### 其他算子中机制或瓶颈相同的经验（cold；按词法匹配，不是语义检索）\n" + "\n".join(cold))
    report["text"] = "\n".join(parts)
    report["cited"] = sorted({s.split()[0] for _, t in warm for s in t.split("源码: ")[1:]}
                             | {s.split()[0] for t in cold for s in t.split("源码: ")[1:]})
    return report
