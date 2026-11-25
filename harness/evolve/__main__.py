"""Harness self-evolution CLI (all output is JSON).

  python -m harness.evolve check --file F [--lang cuda]      run active rules on a kernel
  python -m harness.evolve list [--slug S]                    recorded failures and proposal state
  python -m harness.evolve show ID                            one failure: meta + paths of concrete kernels
  python -m harness.evolve propose ID --agent claude          agent drafts a rule + fixtures; gate runs
  python -m harness.evolve gate --rule R --fixtures D         validate a rule (bad fire, good+corpus silent)
  python -m harness.evolve accept ID [--severity error]       human: install rule + fixtures as regression
  python -m harness.evolve reject ID --reason TEXT
  python -m harness.evolve stats                              per-rule hits vs. measured outcomes
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import tomllib

from . import corpus, propose

REPO = Path(__file__).resolve().parents[2]


def stats(repo: Path) -> dict:
    """Each rule's warnings joined with what the GPU later said about the same candidate."""
    log = repo / "archive" / "rounds.jsonl"
    out: dict = {}
    for line in log.read_text().splitlines() if log.is_file() else ():
        row = json.loads(line) if line.strip() else {}
        for f in row.get("rule_findings", []):
            s = out.setdefault(f["rule"], dict(fired=0, blocked=0, then_correct=[], then_failed=[]))
            s["fired"] += 1
            status = corpus.normalize_status(row.get("status"))
            ref = f"{row.get('slug')}/{row.get('ts')}"
            if row.get("status") == "Rule Error":
                s["blocked"] += 1
            elif status == "ACCEPTED":
                s["then_correct"].append(ref)        # candidate false positive: inspect, add a good fixture
            elif status in corpus.FAILURE_KINDS:
                s["then_failed"].append(ref)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("--file", type=Path, required=True); c.add_argument("--lang")
    ls = sub.add_parser("list"); ls.add_argument("--slug")
    sh = sub.add_parser("show"); sh.add_argument("id")
    pr = sub.add_parser("propose"); pr.add_argument("id"); pr.add_argument("--agent", default="claude")
    pr.add_argument("--timeout", type=int, default=1800)
    g = sub.add_parser("gate"); g.add_argument("--rule", type=Path, required=True)
    g.add_argument("--fixtures", type=Path); g.add_argument("--repo", type=Path, default=REPO)
    acc = sub.add_parser("accept"); acc.add_argument("id"); acc.add_argument("--severity", choices=["warning", "error"])
    rj = sub.add_parser("reject"); rj.add_argument("id"); rj.add_argument("--reason", required=True)
    sub.add_parser("stats")
    a = ap.parse_args(argv)

    if a.cmd == "check":
        from harness import rules
        from harness.schedule import lower
        lang = a.lang or ("cute" if a.file.suffix == ".py" else "cuda")
        source = a.file.read_text()
        try:
            source, meta = lower(source, lang)
        except ValueError:
            meta = None
        found = rules.run(source, lang, (meta or {}).get("plan"))
        result = dict(file=str(a.file), findings=found, ok=not any(f["severity"] == "error" for f in found))
    elif a.cmd == "list":
        result = [dict(id=f["id"], kind=f["kind"], novel=f["novel"], signature=f["signature"],
                       reason=f["reason"][:160], proposal=propose.status(propose.proposal_dir(REPO, f["id"])))
                  for f in corpus.failures(REPO, a.slug)]
    elif a.cmd == "show":
        d = corpus.root(REPO) / a.id
        result = json.loads((d / "failure.json").read_text()) | {"files": sorted(str(p.relative_to(REPO)) for p in d.iterdir())}
    elif a.cmd == "propose":
        cmd = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())[a.agent]["cmd"]
        log = REPO / "logs" / f"evolve-{a.id.replace('/', '_')}-{time.time_ns()}.log"
        result = propose.run(REPO, a.id, cmd, a.timeout, log)
    elif a.cmd == "gate":
        from .gate import gate
        fixtures = a.fixtures or a.rule.parent / "fixtures"
        result = gate(a.rule.resolve(), fixtures.resolve(), corpus.known_good(a.repo.resolve()), a.repo.resolve())
    elif a.cmd == "accept":
        result = propose.accept(REPO, a.id, severity=a.severity)
    elif a.cmd == "reject":
        result = propose.reject(REPO, a.id, a.reason)
    else:
        result = stats(REPO)
    print(json.dumps(result, ensure_ascii=False))
    ok = not isinstance(result, dict) or result.get("ok", True) is not False and result.get("state") not in (
        "gate_failed", "agent_failed", "conflict")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
