"""Turn a recorded failure into a gated rule proposal written by an agent; a human accepts it."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

from . import corpus
from .gate import gate_isolated

PROPOSED = Path("harness/rules/proposed")
AGENT_OUTPUTS = ("rule.py", "PROPOSAL.md", "fixtures/bad/minimal_1{ext}", "fixtures/bad/minimal_2{ext}",
                 "fixtures/good/variant_1{ext}", "fixtures/good/variant_2{ext}")


def proposal_dir(repo: Path, failure_id: str) -> Path:
    return repo / PROPOSED / failure_id.replace("/", "__")


def prepare(repo: Path, failure_id: str) -> tuple[Path, dict]:
    """Stage the concrete kernels as fixtures before the agent sees them."""
    fdir = corpus.root(repo) / failure_id
    meta = json.loads((fdir / "failure.json").read_text())
    ext = ".py" if meta["lang"] == "cute" else ".cu"
    pdir = proposal_dir(repo, failure_id)
    (pdir / "fixtures/bad").mkdir(parents=True, exist_ok=True)
    (pdir / "fixtures/good").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fdir / f"kernel{ext}", pdir / f"fixtures/bad/failure{ext}")
    if (fdir / f"parent{ext}").is_file():
        shutil.copyfile(fdir / f"parent{ext}", pdir / f"fixtures/good/parent{ext}")
    shutil.copyfile(fdir / "failure.json", pdir / "FAILURE.json")
    return pdir, meta


def render(repo: Path, pdir: Path, meta: dict) -> str:
    ext = ".py" if meta["lang"] == "cute" else ".cu"
    tpl = (repo / "harness/evolve/tool_prompt.md").read_text()
    return tpl.format(proposal=pdir.relative_to(repo), failure_dir=Path("archive/failures") / meta["id"], ext=ext,
                      kind=meta["kind"], status=meta["status"], reason=str(meta["reason"])[:1500],
                      hypothesis=meta.get("hypothesis") or "?", lang=meta["lang"], failure_id=meta["id"])


def status(pdir: Path) -> dict:
    p = pdir / "STATUS.json"
    return json.loads(p.read_text()) if p.is_file() else {"state": "staged"}


def set_status(pdir: Path, **fields) -> dict:
    data = status(pdir) | fields | {"updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (pdir / "STATUS.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return data


def run(repo: Path, failure_id: str, cmd_template: list[str], timeout_s: int, log: Path) -> dict:
    from harness.loop.workspace import session

    pdir, meta = prepare(repo, failure_id)
    ext = ".py" if meta["lang"] == "cute" else ".cu"
    rel = pdir.relative_to(repo)
    outputs = {str(rel / o.format(ext=ext)) for o in AGENT_OUTPUTS}
    inputs = [p.relative_to(repo) for p in pdir.rglob("*") if p.is_file()]
    inputs += [p.relative_to(repo) for p in (corpus.root(repo) / failure_id).glob("*") if p.is_file()]
    for d in ("harness/rules/active", "harness/rules/fixtures", "harness/evolve", "harness/loop", "harness/lint",
              "docs/knowledge"):
        inputs += [p.relative_to(repo) for p in (repo / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    inputs += [Path("harness/__init__.py"), Path("harness/rules/__init__.py"), Path("harness/rules/api.py"),
               Path("harness/schedule.py"), Path("harness/pipeline.py"), Path("harness/tma.py"),
               Path("harness/sol/__init__.py"), Path("harness/sol/specs.py"), Path("docs/SCHEDULE_V2.md"),
               Path("AGENTS.md")]
    inputs += [p.relative_to(repo) for p in corpus.known_good(repo, meta["lang"])]
    prompt = render(repo, pdir, meta)
    cmd = [c.replace("{prompt}", prompt) for c in cmd_template]
    log.parent.mkdir(parents=True, exist_ok=True)
    rc = session(repo, sorted(set(map(str, inputs))), outputs, cmd, timeout_s, log)
    if rc:
        return set_status(pdir, state="agent_failed", rc=rc,
                          detail="126 = agent touched a file outside its outputs (e.g. edited the preserved failure)")
    text = (pdir / "PROPOSAL.md").read_text() if (pdir / "PROPOSAL.md").is_file() else ""
    if "NO_RULE" in text or not (pdir / "rule.py").is_file():
        return set_status(pdir, state="no_rule", detail=text[-800:] or "agent wrote neither rule.py nor PROPOSAL.md")
    report = gate_isolated(pdir / "rule.py", pdir / "fixtures", repo)
    (pdir / "gate.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return set_status(pdir, state="gated" if report.get("ok") else "gate_failed", rule_id=report.get("id"),
                      gate_error=report.get("error"))


def accept(repo: Path, failure_id: str, *, severity: str | None = None) -> dict:
    """Human step: re-gate, then install the rule and its fixtures as permanent regression tests."""
    pdir = proposal_dir(repo, failure_id)
    report = gate_isolated(pdir / "rule.py", pdir / "fixtures", repo)
    if not report.get("ok"):
        return set_status(pdir, state="gate_failed", gate_error=report.get("error"))
    rule_id = report["id"]
    active = repo / "harness/rules/active" / f"{rule_id}.py"
    if active.exists():
        return set_status(pdir, state="conflict", detail=f"active rule {rule_id} already exists")
    text = (pdir / "rule.py").read_text()
    if severity and severity != report["severity"]:
        text = text.replace(f'"severity": "{report["severity"]}"', f'"severity": "{severity}"', 1)
    active.write_text(text)
    dest = repo / "harness/rules/fixtures" / rule_id
    for kind in ("bad", "good"):
        (dest / kind).mkdir(parents=True, exist_ok=True)
        for f in (pdir / "fixtures" / kind).glob("*"):
            name = f.name if f.stem not in ("failure", "parent") else f"{failure_id.replace('/', '_')}_{f.name}"
            shutil.copyfile(f, dest / kind / name)
    return set_status(pdir, state="accepted", rule_id=rule_id, installed=str(active.relative_to(repo)))


def reject(repo: Path, failure_id: str, reason: str) -> dict:
    return set_status(proposal_dir(repo, failure_id), state="rejected", reason=reason)
