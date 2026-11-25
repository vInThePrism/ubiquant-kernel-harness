"""python -m harness.probe build --file SOLUTION.cu -o PROBE.cu
python -m harness.probe run --contest C --problem SLUG [--file SOLUTION.cu]   # one platform Run, on your machine
python -m harness.probe ingest --stdout-file RUN_STDOUT.txt --contest C --problem SLUG

`run` wraps the problem's current CUDA solution with the arch probe, submits it as a Run (not a
Submit) through harness.platform_exec, parses the report and records certified facts in
docs/knowledge/facts.json. `ingest` does the last two steps for stdout pasted from the web page.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tomllib

from . import facts, inject, merge, parse

REPO = Path(__file__).resolve().parents[2]
FACTS = REPO / "docs" / "knowledge" / "facts.json"


def record(stdout: str, contest: str, problem: str) -> dict:
    report = parse(stdout)
    entries = facts(report, contest=contest, problem=problem)
    merge(FACTS, entries)
    return dict(report={k: {x: y for x, y in v.items() if x != "raw"} for k, v in report.items()},
                facts={f["id"]: f["status"] for f in entries}, written=str(FACTS.relative_to(REPO)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--file", type=Path, required=True); b.add_argument("-o", type=Path, required=True)
    r = sub.add_parser("run"); r.add_argument("--contest", required=True); r.add_argument("--problem", required=True)
    r.add_argument("--file", type=Path); r.add_argument("--timeout", type=int, default=600)
    i = sub.add_parser("ingest"); i.add_argument("--stdout-file", type=Path, required=True)
    i.add_argument("--contest", required=True); i.add_argument("--problem", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        a.o.write_text(inject(a.file.read_text()))
        result = {"written": str(a.o)}
    elif a.cmd == "ingest":
        result = record(a.stdout_file.read_text(), a.contest, a.problem)
    else:
        src = a.file
        if src is None:
            cfg = tomllib.loads((REPO / "problems" / a.problem / "problem.toml").read_text())
            src = REPO / cfg["solution"]
        out = REPO / "problems" / a.problem / "scratch" / "arch_probe.cu"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(inject(src.read_text()))
        lint = subprocess.run([sys.executable, "-m", "harness.lint", "--lang", "cuda", str(out)], cwd=REPO,
                              capture_output=True, text=True)
        if '"ok": true' not in lint.stdout:
            print(json.dumps({"error": "probe source failed lint", "lint": lint.stdout[-800:]}))
            return 2
        p = subprocess.run([sys.executable, "-m", "harness.platform_exec", "run", "--contest", a.contest,
                            "--problem", a.problem, "--lang", "cuda", "--file", str(out)],
                           cwd=REPO, capture_output=True, text=True, timeout=a.timeout)
        run = next((json.loads(l) for l in reversed(p.stdout.splitlines()) if l.startswith("{")), None)
        if not run:
            print(json.dumps({"error": "platform run produced no JSON", "stderr": p.stderr[-800:]}))
            return 2
        result = record(run.get("stdout", ""), a.contest, a.problem) | {"run_status": run.get("status")}
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
