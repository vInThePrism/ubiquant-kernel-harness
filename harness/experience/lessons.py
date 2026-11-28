"""算子家族路由 + IQuest 练习赛迁移经验（来自 ForgeKernel 交接包，见 docs/knowledge/iquest/NOTICE.md）。

对应 ForgeKernel 竞赛 harness 的 `route`（按题面信号选家族、给搜索空间与正确性风险）和
`knowledge recall`（同题经验优先，其次同家族的迁移假设）。

  python -m harness.experience route   --problem kl-loss
  python -m harness.experience lessons --problem kl-loss

题面文本取本地 `problems/<slug>/spec/`（gitignore）、`notes.md`、参考 `def.py`；不读 URL 和标题。
同名题匹配用 slug；同家族匹配用题面信号。跨题经验一律标为"待本题验证的假设"。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "docs/knowledge/iquest"
_PREFIX = re.compile(r"^practice-\d{4}-\d{2}-\d{2}-")
# 交接包里 lesson 的家族名比 operator_families 多（activation/loss/epilogue…），映射回路由用的 9 个家族
_ALIAS = {"activation": "elementwise", "loss": "elementwise", "epilogue": "gemm", "matmul": "gemm",
          "matrix_power": "gemm", "stencil": "convolution", "histogram": "reduction"}


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _ranked() -> dict:
    return _read_json(ROOT / "ranked_lessons.json", {}).get("problems", {})


def skills() -> dict:
    return _read_json(ROOT / "operator_families.json", {})


def _clip(text, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def problem_text(slug: str, repo: Path = REPO) -> str:
    pd = repo / "problems" / slug
    parts = []
    for path in [*sorted((pd / "spec").glob("*.md")), *sorted((pd / "spec").glob("*.txt")), pd / "notes.md",
                 repo / "vendor/refs/tensara__problems/problems" / slug / "def.py"]:
        try:
            parts.append(path.read_text(encoding="utf-8", errors="replace")[:20000])
        except OSError:
            continue
    # 和 ForgeKernel 一样：跳过标题/网址行，只用语义句子当线索
    lines = [l for t in parts for l in t.splitlines()
             if l.strip() and not re.match(r"\s*(?:#|title|url|标题)\s*[:=：]?", l, re.I)]
    return "\n".join(lines)


def route(slug: str, text: str | None = None) -> dict:
    """按信号命中数给家族排序。没有任何命中时 primary=unknown，搜索空间提示先拆清输入输出与依赖。"""
    text = problem_text(slug) if text is None else text
    catalog = skills()
    hits = {}
    for family, skill in catalog.items():
        n = sum(len(re.findall(sig, text, re.I)) for sig in skill.get("signals", []))
        if n:
            hits[family] = n
    families = sorted(hits, key=lambda f: (-hits[f], f))
    plans = [dict(family=f, plan=catalog[f]["plan"], risk=catalog[f]["correctness_risk"]) for f in families]
    return {
        "problem": slug,
        "primary_family": families[0] if families else "unknown",
        "families": families,
        "signal_hits": hits,
        "confidence": "high" if len(families) == 1 else "medium" if families else "low",
        "search_space": plans or [dict(family="unknown",
                                       plan="把题面拆成输入、输出与依赖，先确定接口，再选算法家族。",
                                       risk="语义或适用条件尚未核实。")],
    }


def _lesson(key: str, submission: str | None) -> dict | None:
    folder = ROOT / "lessons" / key
    if submission and (folder / submission / "lesson.json").is_file():
        return _read_json(folder / submission / "lesson.json", None)
    found = sorted(folder.glob("*/lesson.json"))
    return _read_json(found[0], None) if found else None


def _families_of(lesson: dict | None) -> set[str]:
    return {_ALIAS.get(f, f) for f in (lesson or {}).get("task_families", [])}


def find(slug: str) -> list[str]:
    """同名且入选（带 transfer_review）的练习赛题。名次靠后的题没有可迁移的结论，只会白占 prompt。"""
    want = slug.lower().replace("_", "-")
    return sorted(k for k, v in _ranked().items() if _PREFIX.sub("", k) == want and v.get("transfer_review"))


def recall(slug: str, families: list[str] | None = None, limit: int = 3) -> list[dict]:
    """同名题优先，其次与本题家族重叠最多的入选题（主家族优先）。"""
    ranked = _ranked()
    families = route(slug)["families"] if families is None else families
    primary = families[0] if families else None
    same = set(find(slug))
    rows = []
    for key, item in ranked.items():
        if not item.get("transfer_review"):
            continue
        lesson = _lesson(key, item.get("submission_id"))
        overlap = _families_of(lesson) & set(families)
        if key not in same and not overlap:
            continue
        rows.append(dict(key=key, same_problem=key in same, overlap=sorted(overlap),
                         rank=item.get("rank"), ranked_accounts=item.get("ranked_accounts"),
                         review=item["transfer_review"], lesson=lesson,
                         _order=(key not in same, primary not in overlap, -len(overlap), key)))
    rows.sort(key=lambda r: r.pop("_order"))
    return rows[:limit]


def lessons_text(slug: str, limit_chars: int = 1400) -> str:
    rows = recall(slug)
    if not rows:
        return ""
    lines = ["\n## 练习赛迁移经验（IQuest 11 月练习赛；别的题的结论只是假设，须在本题上验证）"]
    for r in rows:
        tag = "同名题" if r["same_problem"] else f"同家族 {'/'.join(r['overlap'])}"
        entry = (f"- {r['key']}（{tag}，官网单题名次 {r['rank']}/{r['ranked_accounts']}）"
                 f"\n  方向：{_clip(r['review'].get('direction'), 150)}\n  审查：{_clip(r['review'].get('checks'), 150)}")
        lesson = r["lesson"] or {}
        if r["same_problem"] and lesson.get("hypothesis"):
            entry += f"\n  做法：{_clip(lesson['hypothesis'], 300)}"
            comparison = (lesson.get("official_solution") or {}).get("comparison") or {}
            if comparison.get("saved_us") is not None:
                entry += (f"\n  该版官网比上一版省 {comparison['saved_us']} µs"
                          f"（{comparison.get('comparison_outcome')}，只测了一次）")
        lines.append(entry)
    lines.append("审查方法：`python -m harness.review`（胜轮/MAD/最大回退项）；缓存条件分歧时先写预测，再用一次官网试投裁决。")
    text = "\n".join(lines) + "\n"
    return text if len(text) <= limit_chars else text[: limit_chars - 2] + "…\n"


def route_text(slug: str) -> str:
    """附在编码轮/反思轮 prompt 里的家族搜索空间（约 100–300 字符）。"""
    r = route(slug)
    if r["primary_family"] == "unknown":
        return ""
    rows = "\n".join(f"- {p['family']}：{p['plan']} 正确性风险：{p['risk']}" for p in r["search_space"][:3])
    return f"\n## 算子家族（按题面信号路由，置信度 {r['confidence']}）\n{rows}\n"
