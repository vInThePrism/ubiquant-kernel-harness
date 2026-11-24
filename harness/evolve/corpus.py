"""Failure corpus: keep the concrete kernel that failed, never only an agent-written summary.

archive/failures/<slug>/<ts>/
    kernel.<ext>    exactly the evaluated source (lowered), byte for byte
    parent.<ext>    the parent it was derived from (normally a verified-correct kernel)
    diff.patch      parent -> kernel
    failure.json    status, evaluator reason, case, sanitizer evidence, rule findings, signature
"""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil

FAILURE_KINDS = {
    "WRONG_ANSWER": "wrong_answer",
    "RUNTIME_ERROR": "runtime_error",
    "SYNCHRONIZATION_ERROR": "sanitizer",
    "TIMEOUT": "timeout",
    "TIME_LIMIT_EXCEEDED": "timeout",
    "MEMORY_LIMIT_EXCEEDED": "memory",
    "COMPILE_ERROR": "compile_escape",   # passed lint + schedule checks, failed in a real compiler
}


def normalize_status(status) -> str:
    return str(status or "").upper().replace(" ", "_")


def classify(rec: dict) -> str | None:
    """Failure kind of a measured round, or None (accepted, slower, or rejected before measurement)."""
    if rec.get("decision") != "invalid" or rec.get("status") in (None, "Schedule Error", "Rule Error"):
        return None
    return FAILURE_KINDS.get(normalize_status(rec.get("status")))


def signature(kind: str, reason: str | None) -> str:
    """Stable identity of 'the same failure': numbers, hex, paths and tmp names erased."""
    text = re.sub(r"0x[0-9a-fA-F]+|\d+(\.\d+)?(e[-+]?\d+)?", "N", str(reason or ""))
    text = re.sub(r"(/[\w.\-]+)+", "PATH", text)
    text = re.sub(r"\s+", " ", text).strip().lower()[:300]
    return hashlib.sha256(f"{kind}|{text}".encode()).hexdigest()[:12]


def root(repo: Path) -> Path:
    return repo / "archive" / "failures"


def failures(repo: Path, slug: str | None = None) -> list[dict]:
    out = []
    for meta in sorted(root(repo).glob(f"{slug or '*'}/*/failure.json")):
        row = json.loads(meta.read_text())
        row["path"] = str(meta.parent.relative_to(repo))
        out.append(row)
    return out


def record(repo: Path, cfg, rec: dict, candidate: Path, parent: Path | None, *, schedule=None) -> tuple[str, bool] | None:
    kind = classify(rec)
    if not kind or not candidate.is_file():
        return None
    reason = rec.get("reason") or rec.get("status")
    sig = signature(kind, reason)
    novel = all(f.get("signature") != sig for f in failures(repo))
    dest = root(repo) / cfg.slug / rec["ts"]
    dest.mkdir(parents=True, exist_ok=True)
    ext = candidate.suffix
    shutil.copyfile(candidate, dest / f"kernel{ext}")
    if parent and parent.is_file():
        shutil.copyfile(parent, dest / f"parent{ext}")
        diff = difflib.unified_diff(parent.read_text().splitlines(keepends=True),
                                    candidate.read_text().splitlines(keepends=True), f"parent{ext}", f"kernel{ext}")
        (dest / "diff.patch").write_text("".join(diff))
    from harness.loop.zoo import mechanisms
    meta = dict(id=f"{cfg.slug}/{rec['ts']}", slug=cfg.slug, lang=cfg.lang, ts=rec["ts"], kind=kind,
                status=rec.get("status"), reason=str(reason)[:2000], signature=sig, novel=novel,
                candidate_sha=rec.get("candidate_sha"), parent_sha=rec.get("parent_sha"),
                hypothesis=rec.get("hypothesis"), change_class=rec.get("change_class"), mechanism=rec.get("mechanism"),
                backend=rec.get("backend"), rule_findings=rec.get("rule_findings", []),
                sanitizers=rec.get("sanitizers", []), evidence=rec.get("evidence"),
                mechanisms=sorted(mechanisms(schedule)) if schedule else [])
    (dest / "failure.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return str(dest.relative_to(repo)), novel


def related(repo: Path, slug: str, tags: set[str], limit: int = 4) -> list[dict]:
    """Same-problem failures first (newest), then other problems sharing schedule mechanisms."""
    own = [f for f in failures(repo, slug)][::-1]
    other = [f for f in failures(repo) if f["slug"] != slug and tags & set(f.get("mechanisms", []))][::-1]
    seen, out = set(), []
    for f in own + other:
        if f["signature"] not in seen:
            seen.add(f["signature"])
            out.append(f)
    return out[:limit]


def known_good(repo: Path, lang: str = "cuda") -> list[Path]:
    """Kernels believed correct: seeds, checked-in solutions, good fixtures, accepted archived candidates."""
    ext = ".cu" if lang == "cuda" else ".py"
    paths = list(repo.glob(f"problems/*/solution/*{ext}")) + list(repo.glob(f"problems/*/seeds/*{ext}"))
    paths += list(repo.glob(f"harness/rules/fixtures/*/good/*{ext}"))
    log = repo / "archive" / "rounds.jsonl"
    if log.is_file():
        for line in log.read_text().splitlines():
            row = json.loads(line) if line.strip() else {}
            if row.get("decision") == "keep" and row.get("lang", "cuda") == lang and row.get("ts"):
                p = repo / "archive" / "candidates" / row["slug"] / (row["ts"] + ext)
                if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == row.get("candidate_sha"):
                    paths.append(p)
    return sorted(set(paths))
