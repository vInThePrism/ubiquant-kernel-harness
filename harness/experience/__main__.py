"""python -m harness.experience retrieve --problem SLUG [--budget 1800] [--lang cuda]
python -m harness.experience stats [--problem SLUG]"""
import argparse
import hashlib
import json
from pathlib import Path
import tomllib

from .graph import build, retrieve

REPO = Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("cmd", choices=["retrieve", "stats"])
ap.add_argument("--problem")
ap.add_argument("--lang")
ap.add_argument("--budget", type=int, default=1800)
a = ap.parse_args()
g = build(REPO)
if a.cmd == "stats":
    nodes = [n for n in g.nodes.values() if not a.problem or n.slug == a.problem]
    print(json.dumps(dict(nodes=len(nodes), keeps=sum(n.decision == "keep" for n in nodes),
                          failures=sum(bool(n.failure) for n in nodes), conditional=sum(n.conditional for n in nodes),
                          branch_points=sum(len(v) > 1 for v in g.children.values())), ensure_ascii=False))
else:
    cfg = tomllib.loads((REPO / "problems" / a.problem / "problem.toml").read_text())
    lang = a.lang or cfg.get("lang", "cuda")
    sol = REPO / cfg["solution"]
    from harness.loop.zoo import mechanisms
    from harness.schedule import lower
    _, sch = lower(sol.read_text(), lang)
    text = retrieve(g, slug=a.problem, lang=lang, parent_sha=hashlib.sha256(sol.read_bytes()).hexdigest(),
                    tags=set(mechanisms(sch)) if sch else set(), budget=a.budget)
    print(text or "(no experience yet)")
