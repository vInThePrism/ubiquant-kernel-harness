"""Deterministic parent selection and measurement provenance for search rounds."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from .digest import case_champions


def measurement_scope(cfg, mode, repo, environment):
    """Local comparisons depend on the case generator, evaluator and actual device."""
    files = [cfg.dir / "problem.toml", cfg.dir / "scalar.ref", cfg.dir / "epilogue.ref", cfg.dir / "holdout.py", repo / "harness/loop/evaluation.py", repo / "harness/schedule.py"]
    if mode != "platform":
        files.extend([cfg.dir / "local.py", *sorted((repo / "harness/local").glob("*.py"))])
    if mode != "local":
        files.extend(sorted((repo / "harness/platform_exec").glob("*.py")))
    for spec in sorted((cfg.dir / "spec").rglob("*")):
        if spec.is_file():
            files.append(spec)
    versions = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files if p.exists()}
    contract = [cfg.slug, cfg.contest, cfg.lang, mode, cfg.sanitizers, versions, environment]
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def choose_parent(rounds, incumbent, archive, suffix, branch_every):
    """Every Nth proposal may fork a case winner. Prefer underexplored, high-impact parents."""
    attempts = [r for r in rounds if r.get("change_class") != "baseline"]
    if not branch_every or (len(attempts) + 1) % branch_every:
        return None
    by_ts = {r.get("ts"): r for r in attempts}
    visits = Counter(r.get("parent_sha") for r in attempts)
    gains = Counter()
    for champ in case_champions(rounds):
        gains[champ["ts"]] += champ["best_us"] - champ["us"]
    for ts in sorted(gains, key=lambda t: (visits[by_ts[t].get("candidate_sha")], -gains[t], t)):
        row = by_ts[ts]
        path = archive / (ts + suffix)
        sha = row.get("candidate_sha")
        if sha != incumbent and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
            return row, path
    return None


def save_evidence(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    temporary.replace(path)
