"""Generate diverse proposals concurrently. Ranking and promotion stay serialized."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
from . import driver


def proposals(cfg, state, agents, families, width, plateau, timeout):
    archive = driver.REPO / "archive/candidates" / cfg.slug
    pool = {}
    for row in state.recent:
        if str(row.get("status")).upper() != "ACCEPTED" or not row.get("total_us") or row.get("screen_decision"):
            continue
        path = archive / (row["ts"] + Path(cfg.solution).suffix)
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == row["candidate_sha"]:
            previous = pool.get(row["candidate_sha"])
            if previous is None or row["total_us"] < previous[0]:
                pool[row["candidate_sha"]] = (row["total_us"], path)
    parents = [p for _, p in sorted(pool.values())[:width]]
    if not parents:
        seed = archive / (str(time.time_ns()) + Path(cfg.solution).suffix)
        seed.write_bytes((driver.REPO / cfg.solution).read_bytes())
        parents = [seed]
    prompt = driver.render_prompt(cfg, state, plateau, driver.make_digest(state.recent),
                                  driver._read(cfg.dir / "scratch/profile_best.txt"))
    def generate(i):
        ts = f"{time.time_ns()}-{i}"
        candidate = archive / (ts + Path(cfg.solution).suffix)
        seed = parents[i % len(parents)]
        report = archive / (ts + ".report.md")
        notes = archive / (ts + ".notes.md")
        pd = cfg.dir.relative_to(driver.REPO)
        outputs = {str(pd / "round_report.md"): report, str(pd / "notes.md"): notes}
        agent = agents[i % len(agents)]
        rc = driver.run_agent(agent, prompt + "\nExplore this algorithm family: " + families[i],
                              timeout, driver.REPO / "logs" / (ts + ".log"), cfg, {cfg.solution, *outputs},
                              rounds=state.recent, seed=seed, candidate=candidate, destinations=outputs)
        return agent, (ts, candidate, seed, rc, driver.parse_report(report.read_text()) if report.exists() else {})
    with ThreadPoolExecutor(max_workers=len(families)) as workers:
        return list(workers.map(generate, range(len(families))))
