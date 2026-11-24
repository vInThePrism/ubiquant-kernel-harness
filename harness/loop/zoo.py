"""Retrieve measured kernels from other problems, ranked by shared schedule mechanisms."""
import hashlib
import json
from pathlib import Path
from harness.schedule import lower


def mechanisms(schedule):
    plan = schedule["plan"]
    tags = {plan["algorithm"]["family"], *(b["copy"] for b in plan["buffers"].values()),
            *(s["op"] for s in plan["algorithm"]["steps"])}
    for p in schedule.get("pipelines", {}).values():
        tags |= {p["copy"], "pipeline", "warp-specialized"}
    if schedule.get("reg_total"):
        tags.add("setmaxnreg")
    if schedule.get("named_barriers"):
        tags.add("named-barrier")
    return tags


def retrieve(repo, cfg, seed, limit=3):
    _, schedule = lower(seed.read_text(), cfg.lang)
    if not schedule:
        return []
    tags = mechanisms(schedule)
    history = repo / "archive/rounds.jsonl"
    hits = {}
    for line in history.read_text().splitlines() if history.exists() else ():
        row = json.loads(line)
        if row["slug"] == cfg.slug or row.get("lang") != cfg.lang or row.get("decision") != "keep":
            continue
        src = Path("archive/candidates") / row["slug"] / (row["ts"] + seed.suffix)
        path = repo / src
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row.get("candidate_sha"):
            continue
        _, prior = lower(path.read_text(), cfg.lang)
        if prior and (shared := tags & mechanisms(prior)):
            hits[src] = (len(shared), sorted(shared))
    return [(path, hits[path][1]) for path in sorted(hits, key=lambda p: (-hits[p][0], str(p)))[:limit]]
