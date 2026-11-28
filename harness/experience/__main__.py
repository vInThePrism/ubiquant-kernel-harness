"""python -m harness.experience retrieve --problem SLUG [--warm-cap N --cold-cap N --window W]
python -m harness.experience stats [--problem SLUG]
python -m harness.experience backfill        # write Case files + Journals from archive/rounds.jsonl
python -m harness.experience lessons --problem SLUG   # IQuest 练习赛同名/同家族题的迁移经验
python -m harness.experience route --problem SLUG     # 按题面信号选算子家族、搜索空间与正确性风险"""
import argparse
import json
from pathlib import Path
import tomllib

from .cases import cases_from_rounds, root, write
from .graph import Budget, build, retrieve, tokens

REPO = Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("cmd", choices=["retrieve", "stats", "backfill", "lessons", "route"])
ap.add_argument("--problem")
ap.add_argument("--warm-cap", type=int, default=Budget.warm_cap)
ap.add_argument("--cold-cap", type=int, default=Budget.cold_cap)
ap.add_argument("--window", type=int, default=Budget.window)
a = ap.parse_args()
if a.cmd == "lessons":
    from .lessons import lessons_text
    print(lessons_text(a.problem) or "no matching IQuest practice lesson")
elif a.cmd == "route":
    from .lessons import route
    print(json.dumps(route(a.problem), ensure_ascii=False, indent=1))
elif a.cmd == "backfill":
    if any((root(REPO) / "cases").glob("*/*.json")):
        raise SystemExit("Case files already exist; backfill only seeds an empty store")
    log = REPO / "archive/rounds.jsonl"
    rows = [json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.is_file() else []
    written = [str(write(REPO, c).relative_to(REPO)) for c in cases_from_rounds(REPO, rows)]
    print(json.dumps({"cases": len(written)}))
elif a.cmd == "stats":
    g = build(REPO)
    nodes = [c for c in g.nodes.values() if not a.problem or c.operator == a.problem]
    outcomes = {}
    for c in nodes:
        outcomes[c.outcome] = outcomes.get(c.outcome, 0) + 1
    print(json.dumps(dict(cases=len(nodes), outcomes=outcomes,
                          branch_points=sum(len(v) > 1 for v in g.children.values())), ensure_ascii=False))
else:
    cfg = tomllib.loads((REPO / "problems" / a.problem / "problem.toml").read_text())
    lang = cfg.get("lang", "cuda")
    from harness.loop.zoo import mechanisms
    from harness.schedule import lower
    sol = REPO / cfg["solution"]
    _, sch = lower(sol.read_text(), lang)
    import hashlib
    rep = retrieve(build(REPO), operator=a.problem, lang=lang, incumbent_sha=hashlib.sha256(sol.read_bytes()).hexdigest(),
                   tags=set(mechanisms(sch)) if sch else set(), hot_tokens=tokens((REPO / "AGENTS.md").read_text()),
                   budget=Budget(window=a.window, warm_cap=a.warm_cap, cold_cap=a.cold_cap))
    print(rep["text"] or json.dumps({k: v for k, v in rep.items() if k != "text"}))
