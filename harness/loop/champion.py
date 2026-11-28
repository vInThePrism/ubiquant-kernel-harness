"""Recover the best known official score and bind it to its measured source."""
import hashlib
import json
from pathlib import Path

from autosubmit.budget import submit_rows

from .digest import load_rounds
from .evaluation import decide


def official_champion(repo, cfg, solution):
    rounds = load_rounds(repo / "archive/rounds.jsonl", cfg.slug)
    archive = repo / "archive/candidates" / cfg.slug
    rows = []
    for row in rounds:
        if (row.get("contest") == cfg.contest and row.get("lang", "cuda") == cfg.lang
                and row.get("backend") == "platform" and row.get("decision") != "invalid"
                and row.get("candidate_sha") and row.get("ts")):
            source = archive / (str(row["ts"]) + solution.suffix)
            rows.append((row, row["candidate_sha"], source))
    for row in submit_rows(cfg.contest, repo / "archive/platform_results.jsonl"):
        if row.get("problem") == cfg.slug and row.get("lang") == cfg.lang and row.get("code_sha256"):
            rows.append((row, row["code_sha256"], repo / row.get("file", "")))
    imported = cfg.dir / "official_baseline.json"
    if imported.is_file():
        row = json.loads(imported.read_text())
        if (row.get("contest"), row.get("problem"), row.get("lang")) == (cfg.contest, cfg.slug, cfg.lang):
            source = repo / row["file"] if row.get("file") else solution
            rows.append((row, row["source_sha"], source))

    from harness.loop.driver import contract_profile
    from harness.contract import row_comparable
    profile = contract_profile(cfg, Path(repo))
    # 计分口径（T_std、计分公式）变了的旧成绩不可比，不能当冠军（ForgeKernel INCOMPARABLE）
    rows = [(row, sha, source) for row, sha, source in rows if decide(row, None, 0) == "keep"
            and isinstance(sha, str) and len(sha) in (16, 64) and row_comparable(cfg.slug, row, profile, repo)]
    if not rows:
        return None
    best_time = min(row["total_us"] for row, _, _ in rows)
    rows.sort(key=lambda item: (item[0]["total_us"], not bool(item[0].get("submission_id")),
                                item[0].get("points") is None))
    for row, sha, source in rows:
        if row["total_us"] != best_time:
            continue
        possible = [solution, source]
        possible.extend(path for _, other_sha, path in rows if other_sha.startswith(sha))
        for path in possible:
            path = Path(path).resolve()
            if path.is_relative_to(repo.resolve()) and path.is_file():
                if hashlib.sha256(path.read_bytes()).hexdigest().startswith(sha):
                    return row, path
    raise ValueError(f"best official result ({best_time} µs) has no matching archived source")
