"""ForgeKernel workflow on this repo (JSON output). See docs/FORGE.md.

  python -m harness.forge oracles                                   suggested reference kernels per problem
  python -m harness.forge distill --problem P --agent claude [--oracle PATHS|reference] [--arch-ref TEXT]
  python -m harness.forge status --problem P                        decisions, next row, gates, M0 freeze
  python -m harness.forge diagnose --problem P --agent claude       diagnose the trajectory + patch the milestone
  python -m harness.forge gate --problem P --milestone M1 --mechanism PASS|FAIL|UNVERIFIED
  python -m harness.forge validate --problem P                      upstream schema check of milestone.md
  python -m harness.forge kb-lint                                   upstream leak lint over the vendored KB
"""
import argparse
import json
from pathlib import Path
import sys
import tomllib

from . import REPO, VENDOR, kb_lint, parse_milestone_dag, validate_milestone
from . import state as st


def cfg_for(slug: str):
    from harness.loop.driver import ProblemCfg
    toml = REPO / "problems" / slug / "problem.toml"
    data = tomllib.loads(toml.read_text()) if toml.is_file() else {}
    return ProblemCfg(slug, data.get("contest", "?"), data.get("lang", "cuda"),
                      data.get("solution", f"problems/{slug}/solution/solution.cu"), data.get("base", 100))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("oracles")
    d = sub.add_parser("distill"); d.add_argument("--problem", required=True); d.add_argument("--agent", default="claude")
    d.add_argument("--oracle"); d.add_argument("--arch-ref"); d.add_argument("--timeout", type=int, default=3600)
    s = sub.add_parser("status"); s.add_argument("--problem", required=True)
    g = sub.add_parser("diagnose"); g.add_argument("--problem", required=True); g.add_argument("--agent", default="claude")
    g.add_argument("--timeout", type=int, default=3600)
    gt = sub.add_parser("gate"); gt.add_argument("--problem", required=True); gt.add_argument("--milestone", required=True)
    gt.add_argument("--mechanism", choices=["PASS", "FAIL", "UNVERIFIED"], required=True)
    v = sub.add_parser("validate"); v.add_argument("--problem", required=True)
    sub.add_parser("kb-lint")
    a = ap.parse_args(argv)

    if a.cmd == "oracles":
        result = tomllib.loads((Path(__file__).with_name("oracles.toml")).read_text())
    elif a.cmd == "distill":
        from .teacher import distill
        spec = a.oracle
        if not spec:
            sug = tomllib.loads((Path(__file__).with_name("oracles.toml")).read_text()).get(a.problem, {})
            spec = ",".join(sug.get("oracle", []))
        if not spec:
            print(json.dumps({"error": "no oracle: pass --oracle PATHS or --oracle reference"})); return 2
        result = distill(cfg_for(a.problem), a.agent, spec, timeout_s=a.timeout, arch_ref=a.arch_ref)
    elif a.cmd == "status":
        text = st.milestone_text(a.problem)
        s = st.sync(a.problem, st.load(a.problem)) if text else {}
        result = dict(milestone=bool(text), version=s.get("version"), next=st.ready(a.problem, s) if text else [],
                      decisions={k: v["status"] for k, v in s.get("decisions", {}).items()},
                      gates=s.get("gates"), frozen_m0=bool(s.get("frozen_m0")), branch=s.get("branch"),
                      oracle=s.get("oracle"))
    elif a.cmd == "diagnose":
        from harness.loop.driver import ROUNDS_LOG
        from .teacher import diagnose_and_patch
        rows = [json.loads(l) for l in ROUNDS_LOG.read_text().splitlines() if l.strip()] if ROUNDS_LOG.is_file() else []
        best = min((r["total_us"] for r in rows if r.get("slug") == a.problem and r.get("decision") == "keep"
                    and isinstance(r.get("total_us"), (int, float))), default=None)
        result = diagnose_and_patch(cfg_for(a.problem), a.agent, best_us=best, timeout_s=a.timeout, reason="manual")
    elif a.cmd == "gate":
        s = st.load(a.problem)
        s.setdefault("gates", {}).setdefault(a.milestone, {})["mechanism"] = a.mechanism
        if a.milestone == "M0" and a.mechanism == "FAIL":
            s["frozen_m0"] = None
        st.save(a.problem, s)
        result = s["gates"]
    elif a.cmd == "validate":
        text = st.milestone_text(a.problem) or ""
        result = dict(violations=validate_milestone(text), decisions=[d.id for d in parse_milestone_dag(text)])
    else:
        result = dict(findings=kb_lint.lint_kb_dir(VENDOR / "hw_kb/cutedsl/sm90"))
    print(json.dumps(result, ensure_ascii=False))
    bad = isinstance(result, dict) and (result.get("ok") is False or result.get("violations") or result.get("findings"))
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
