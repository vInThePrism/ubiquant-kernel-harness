"""Teacher (ForgeKernel's arch agent) sessions: distill a milestone from a reference, then diagnose
the student's trajectory and patch the milestone. Runs in this repo's sandboxed session: the
teacher may write only its declared outputs, and the student never receives the oracle files.

Upstream behaviour kept: authoring-mode validation of a fresh milestone with re-prompts on
violations, patch-mode validation against the pre-patch text, prefix-reuse invalidation of done
decisions via forgekernel.resume.compute_resume, REVERT_PATCH directions remembered in the meta
trajectory so they are not proposed again.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import time
import tomllib

from . import REPO, VENDOR, compute_resume, parse_milestone_dag, validate_milestone
from . import prompts, state as st

MAX_REPROMPTS = 3


LEAK_MIN_CHARS = 40


def leaked_lines(milestone: str, oracle: list[Path]) -> list[str]:
    """L0 code boundary, checked mechanically: milestone lines copied verbatim from the oracle."""
    src = set()
    for p in oracle:
        src |= {re.sub(r"\s+", " ", l).strip() for l in p.read_text(errors="replace").splitlines()}
    out = []
    for line in milestone.splitlines():
        norm = re.sub(r"\s+", " ", line).strip().strip("`")
        if len(norm) >= LEAK_MIN_CHARS and norm in src:
            out.append(norm[:120])
    return out


def _check(text: str, oracle: list[Path], **kw) -> list[str]:
    v = validate_milestone(text, **kw)
    v += [f"L0: line copied verbatim from the oracle: {l}" for l in leaked_lines(text, oracle)]
    return v


def _cmd(agent: str, prompt: str) -> list[str]:
    tpl = tomllib.loads((REPO / "harness/loop/agents.toml").read_text())[agent]["cmd"]
    return [c.replace("{prompt}", prompt) for c in tpl]


def _inputs(slug: str, oracle: list[Path]) -> list[str]:
    files: list[Path] = list(oracle)
    for d in ("meta", "hw_kb/cutedsl/sm90"):
        files += [p for p in (VENDOR / d).rglob("*") if p.is_file()]
    files += [VENDOR / f for f in ("meta_milestone.md", "docs/milestones-template.md", "hw_kb/README.md",
                                    "hw_kb/cutedsl/README.md", "hw_kb/cutedsl/TEMPLATE.md", "LICENSE", "NOTICE")]
    files += list((REPO / "docs/knowledge").glob("*")) + [REPO / "docs/SCHEDULE_V2.md", REPO / "AGENTS.md"]
    pd = REPO / "problems" / slug
    files += [p for p in pd.rglob("*") if p.is_file() and "scratch" not in p.parts]
    return sorted({str(p.relative_to(REPO)) for p in files if p.is_file() and p.resolve().is_relative_to(REPO)})


def resolve_oracle(slug: str, spec: str) -> list[Path]:
    """Comma-separated paths, or `reference` = the latest sealed generation (ForgeKernel self-evolution)."""
    out = []
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        if item == "reference":
            from harness.promote import chain
            gens = chain(REPO, slug)
            if not gens:
                raise FileNotFoundError(f"no sealed reference generation for {slug}")
            out.append(REPO / gens[-1]["kernel"])
        else:
            p = Path(item)
            p = p if p.is_absolute() else REPO / p
            if not p.is_file():
                raise FileNotFoundError(item)
            out.append(p)
    return out


def _session(slug: str, agent: str, prompt: str, outputs: set[str], oracle: list[Path], timeout_s: int, tag: str) -> int:
    from harness.loop.workspace import session
    log = REPO / "logs" / f"forge-{slug}-{tag}-{time.time_ns()}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    return session(REPO, _inputs(slug, oracle), outputs, _cmd(agent, prompt), timeout_s, log)


def _meta_append(slug: str, row: dict) -> None:
    p = st.paths(slug)["meta"]
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(row | {"time": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False) + "\n")


def _meta_rows(slug: str) -> list[dict]:
    p = st.paths(slug)["meta"]
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.is_file() else []


def distill(cfg, agent: str, oracle_spec: str, *, timeout_s: int = 3600, arch_ref: str | None = None) -> dict:
    """Write milestone v1 from the oracle (upstream distill_prompt), re-prompting on schema violations."""
    P = st.paths(cfg.slug)
    oracle = resolve_oracle(cfg.slug, oracle_spec)
    binds = prompts.bindings(cfg, oracle=oracle, milestone=P["milestone"], arch_ref=arch_ref)
    note = f"只写 `{P['milestone'].relative_to(REPO)}`（新建）。不要写其他文件。"
    prompt = prompts.render("distill", cfg, binds, note)
    rel = str(P["milestone"].relative_to(REPO))
    violations: list[str] = []
    for attempt in range(MAX_REPROMPTS + 1):
        extra = "" if not violations else (
            "\n\n## 上一版里程碑未通过格式校验（forgekernel.milestone.validate_milestone，authoring 模式）\n"
            + "\n".join(f"- {v}" for v in violations[:30]) + "\n只修这些问题，保留其余内容。")
        rc = _session(cfg.slug, agent, prompt + extra, {rel}, oracle, timeout_s, f"distill{attempt}")
        if rc:
            return dict(ok=False, rc=rc, attempt=attempt)
        text = P["milestone"].read_text(encoding="utf-8") if P["milestone"].is_file() else ""
        violations = _check(text, oracle, authoring=True) if text else ["milestone file was not written"]
        if not violations:
            break
    if violations:
        return dict(ok=False, violations=violations[:30])
    version = max([r.get("version", 0) for r in _meta_rows(cfg.slug)] + [0]) + 1
    oracle_rel = [str(p.relative_to(REPO)) for p in oracle]
    s = st.reset(cfg.slug, oracle=oracle_rel, version=version)
    _meta_append(cfg.slug, dict(step="distill", version=version, oracle=oracle_rel, decisions=len(s["decisions"])))
    return dict(ok=True, version=version, decisions=list(s["decisions"]), milestone=rel)


def trajectory(cfg) -> Path:
    """Objective student record for the teacher (no student interpretation), from rounds + Cases."""
    from harness.experience import build
    rows_path = REPO / "archive" / "rounds.jsonl"
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()] if rows_path.is_file() else []
    rows = [r for r in rows if r.get("slug") == cfg.slug]
    g = build(REPO)
    lines = [f"# {cfg.slug} student trajectory (objective; generated {time.strftime('%Y-%m-%d %H:%M')})",
             "| iter | ts | decision row | change | correctness | total μs | KEEP/REVERT | profiler class | failure text |",
             "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows):
        c = g.nodes.get(f"{cfg.slug}/{r.get('ts')}")
        verdict = {"keep": "KEEP", "discard": "REVERT"}.get(r.get("decision"), str(r.get("decision")).upper())
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            i, r.get("ts"), r.get("decision_id") or "-", f"{r.get('change_class')}: {str(r.get('hypothesis') or '')[:90]}",
            r.get("status") or "-", r.get("total_us") if r.get("total_us") is not None else "-", verdict,
            ",".join(c.diagnosis) if c else "-", str(r.get("reason") or "")[:120].replace("|", "/")))
        if c and c.case_speedups:
            lines.append(f"|  |  | per-shape r vs parent | " + " ".join(f"{k}={v:.3f}" for k, v in sorted(c.case_speedups.items()))
                         + " |  |  |  |  |  |")
    p = st.paths(cfg.slug)["trajectory"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n")
    return p


def _meta_trajectory_file(slug: str, best_us: float | None) -> Path:
    """Resolve pending patch results (KEEP_PATCH if the best improved since, else REVERT_PATCH)."""
    rows = _meta_rows(slug)
    for r in rows:
        if r.get("step") == "patch" and r.get("result") == "pending" and best_us is not None:
            before = r.get("best_us_at_patch")
            r["result"] = "KEEP_PATCH" if before is None or best_us < before * 0.985 else "REVERT_PATCH"
    p = st.paths(slug)["meta"]
    if rows:
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    md = p.with_suffix(".md")
    md.write_text("# meta trajectory\n" + "\n".join(
        f"- {r.get('time')} {r.get('step')} v{r.get('version', '')} "
        + " ".join(f"{k}={r[k]}" for k in ("cause_class", "patch_class", "changed", "patch_direction", "result") if r.get(k))
        for r in rows) + "\n")
    return md


def _fields(text: str, keys: tuple[str, ...]) -> dict:
    out = {}
    for k in keys:
        m = re.search(rf"(?m)^\s*{k}:\s*(.+)$", text)
        if m:
            out[k] = m.group(1).strip()
    return out


def diagnose_and_patch(cfg, agent: str, *, best_us: float | None, timeout_s: int = 3600, reason: str = "") -> dict:
    """Upstream diagnose step (writes forge/diagnosis.md), then patch step (edits milestone.md)."""
    P = st.paths(cfg.slug)
    s = st.load(cfg.slug)
    if not P["milestone"].is_file():
        return dict(ok=False, reason="no milestone; run distill first")
    oracle = [REPO / o for o in s.get("oracle", []) if (REPO / o).is_file()]
    traj = trajectory(cfg)
    meta = _meta_trajectory_file(cfg.slug, best_us)
    binds = prompts.bindings(cfg, oracle=oracle, milestone=P["milestone"], trajectory=traj, meta_trajectory=meta,
                             diagnosis=P["diagnosis"])
    d_rel = str(P["diagnosis"].relative_to(REPO))
    why = f"\n\n## 本次进入诊断的原因\n{reason}\n" if reason else ""
    rc = _session(cfg.slug, agent, prompts.render("diagnose", cfg, binds, f"把结构化诊断（Output 段的全部字段）写到 `{d_rel}`。只写这个文件。") + why,
                  {d_rel}, oracle, timeout_s, "diagnose")
    if rc or not P["diagnosis"].is_file():
        return dict(ok=False, rc=rc, step="diagnose")
    diag = _fields(P["diagnosis"].read_text(), ("cause_class", "patch_kind", "patch_direction", "deficient_locus"))
    if diag.get("patch_kind", "").startswith("none"):
        _meta_append(cfg.slug, dict(step="diagnose", **diag, result="no-patch"))
        return dict(ok=True, patched=False, diagnosis=diag)

    before = P["milestone"].read_text(encoding="utf-8")
    m_rel, r_rel = str(P["milestone"].relative_to(REPO)), str(P["patch"].relative_to(REPO))
    note = f"直接编辑 `{m_rel}`，再把 Output 段的报告表写到 `{r_rel}`。只写这两个文件。"
    violations: list[str] = []
    for attempt in range(MAX_REPROMPTS + 1):
        extra = "" if not violations else (
            "\n\n## 补丁后的里程碑未通过格式校验（patch 模式，只检查新增的 gate 行）\n"
            + "\n".join(f"- {v}" for v in violations[:30]))
        rc = _session(cfg.slug, agent, prompts.render("patch", cfg, binds, note) + extra, {m_rel, r_rel}, oracle,
                      timeout_s, f"patch{attempt}")
        if rc:
            P["milestone"].write_text(before, encoding="utf-8")
            return dict(ok=False, rc=rc, step="patch")
        violations = _check(P["milestone"].read_text(encoding="utf-8"), oracle, baseline=before)
        if not violations:
            break
    if violations:
        P["milestone"].write_text(before, encoding="utf-8")
        return dict(ok=False, step="patch", violations=violations[:30], restored=True)

    after = P["milestone"].read_text(encoding="utf-8")
    old_b, new_b = st.decision_blocks(before), st.decision_blocks(after)
    changed = sorted(k for k in set(old_b) | set(new_b) if old_b.get(k) != new_b.get(k))
    report = _fields(P["patch"].read_text(), ("patch_class", "changed_entries")) if P["patch"].is_file() else {}
    s = st.sync(cfg.slug, st.load(cfg.slug))
    done_order = sorted((k for k, v in s["decisions"].items() if v["status"] == "done"),
                        key=lambda k: s["decisions"][k].get("ts") or "")
    dag = {d.id: d for d in parse_milestone_dag(after)}
    traj_dec = [dag[k] for k in done_order if k in dag]
    plan = compute_resume(traj_dec, changed)
    for did in plan.invalidated + [c for c in changed if c in s["decisions"]]:
        s["decisions"][did].update(status="pending")
    if any(st.phase(c) == "M0" for c in changed):
        s["frozen_m0"] = None
        s["gates"].pop("M0", None)
    s["version"] = s.get("version", 1) + 1
    s["rounds_since_teacher"] = 0
    st.save(cfg.slug, s)
    _meta_append(cfg.slug, dict(step="patch", version=s["version"], **diag, patch_class=report.get("patch_class"),
                                changed=changed, invalidated=plan.invalidated, best_us_at_patch=best_us, result="pending"))
    return dict(ok=True, patched=True, diagnosis=diag, changed=changed, invalidated=plan.invalidated,
                m0_reopened=s["frozen_m0"] is None and any(st.phase(c) == "M0" for c in changed))
