"""Self-evolution loop: concrete failures are preserved, agent-drafted rules are gated, humans accept."""
import json
from pathlib import Path
import shutil
import sys

import pytest

from harness.evolve import corpus, propose
from harness.evolve.gate import gate, gate_isolated, static_violations
from harness.loop import driver

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "problems/gemm-relu/seeds/tma_pipeline.cu"
FIX = ROOT / "harness/rules/fixtures/elected-publish-without-warp-sync"

GOOD_RULE = '''import re
from harness.rules import api
RULE = {"id": "lane0-free-needs-syncwarp", "lang": "cuda", "severity": "warning",
        "summary": "lane 0 frees a page with no prior __syncwarp", "origin": "gemm-relu/1"}
def check(ctx):
    out = []
    for blk in api.if_blocks(ctx.code, r"lane\\s*==\\s*0", start=ctx.body_start):
        m = re.search(r"atomicAdd\\s*\\(", ctx.code[blk.open:blk.close])
        if m and not re.search(r"__syncwarp\\s*\\(", api.preceding_in_iteration(ctx.code, blk.start)):
            out.append((blk.open + m.start(), "lane 0 frees the page before sibling lanes finished: add __syncwarp()"))
    return out
'''
OVERBROAD = GOOD_RULE.replace('"lane0-free-needs-syncwarp"', '"overbroad"').replace(
    "def check(ctx):", "def check(ctx):\n    return [(0, 'everything is wrong')]")


class Cfg:
    slug, lang = "gemm-relu", "cuda"


def make_repo(tmp_path):
    """Minimal repo layout: one checked-in solution forms the known-good corpus."""
    sol = tmp_path / "problems/gemm-relu/solution"
    sol.mkdir(parents=True)
    shutil.copyfile(SEED, sol / "solution.cu")
    shutil.copytree(ROOT / "harness/evolve", tmp_path / "harness/evolve")
    (tmp_path / "harness/rules/active").mkdir(parents=True)
    (tmp_path / "harness/rules/fixtures").mkdir(parents=True)
    shutil.copytree(ROOT / "harness/loop", tmp_path / "harness/loop", ignore=shutil.ignore_patterns("__pycache__"))
    return tmp_path


def record_page_free_failure(repo, ts="1"):
    cand = repo / "cand.cu"
    shutil.copyfile(FIX / "bad/page_free_early.cu", cand)
    parent = repo / "parent.cu"
    shutil.copyfile(FIX / "good/page_free_synced.cu", parent)
    rec = dict(ts=ts, decision="invalid", status="Wrong Answer", reason="B=33: max diff 0.41 at idx 1022",
               candidate_sha="c", parent_sha="p", hypothesis="free pages early to raise reuse")
    return corpus.record(repo, Cfg, rec, cand, parent)


def test_failure_corpus_keeps_concrete_kernel_parent_and_diff(tmp_path):
    repo = make_repo(tmp_path)
    path, novel = record_page_free_failure(repo)
    d = repo / path
    assert novel and (d / "kernel.cu").read_bytes() == (FIX / "bad/page_free_early.cu").read_bytes()
    assert (d / "parent.cu").is_file() and "-    __syncwarp();" in (d / "diff.patch").read_text()
    meta = json.loads((d / "failure.json").read_text())
    assert meta["kind"] == "wrong_answer" and meta["id"] == "gemm-relu/1"
    # Same failure modulo numbers is not novel; a different evaluator message is.
    rec = dict(ts="2", decision="invalid", status="Wrong Answer", reason="B=512: max diff 0.07 at idx 9")
    assert corpus.record(repo, Cfg, rec, repo / "cand.cu", None)[1] is False
    assert corpus.record(repo, Cfg, dict(rec, ts="3", status="Runtime Error", reason="illegal address"), repo / "cand.cu", None)[1]


@pytest.mark.parametrize("rec,kind", [
    (dict(decision="invalid", status="Synchronization Error"), "sanitizer"),
    (dict(decision="invalid", status="Compile Error"), "compile_escape"),
    (dict(decision="invalid", status="Rule Error"), None),
    (dict(decision="invalid", status="Schedule Error"), None),
    (dict(decision="discard", status="Accepted"), None),
    (dict(decision="invalid", status="Unconfirmed"), None),
])
def test_classify(rec, kind):
    assert corpus.classify(rec) == kind


def stage_proposal(repo, rule_text, extra_good=None):
    path, _ = record_page_free_failure(repo)
    pdir, _ = propose.prepare(repo, "gemm-relu/1")
    (pdir / "rule.py").write_text(rule_text)
    if extra_good:
        (pdir / "fixtures/good/variant_1.cu").write_text(extra_good)
    return pdir


def test_gate_accepts_a_rule_that_generalizes(tmp_path):
    repo = make_repo(tmp_path)
    pdir = stage_proposal(repo, GOOD_RULE)
    report = gate(pdir / "rule.py", pdir / "fixtures", corpus.known_good(repo), repo)
    assert report["ok"], report
    assert report["bad_checked"] == 1 and report["good_checked"] == 1 and report["corpus_checked"] == 1


def test_gate_rejects_overbroad_rule_with_concrete_false_positives(tmp_path):
    repo = make_repo(tmp_path)
    pdir = stage_proposal(repo, OVERBROAD)
    report = gate(pdir / "rule.py", pdir / "fixtures", corpus.known_good(repo), repo)
    assert not report["ok"]
    assert report["good_flagged"][0]["file"].endswith("parent.cu")
    assert report["corpus_flagged"][0]["file"] == "problems/gemm-relu/solution/solution.cu"


def test_gate_rejects_rule_that_misses_the_preserved_failure(tmp_path):
    repo = make_repo(tmp_path)
    pdir = stage_proposal(repo, GOOD_RULE.replace("atomicAdd", "atomicCAS"))
    report = gate(pdir / "rule.py", pdir / "fixtures", corpus.known_good(repo), repo)
    assert report["bad_missed"] == ["harness/rules/proposed/gemm-relu__1/fixtures/bad/failure.cu"]


@pytest.mark.parametrize("snippet", ["import os", "import subprocess", "open('x')", "eval('1')", "x.__class__"])
def test_gate_static_sandbox(tmp_path, snippet):
    p = tmp_path / "rule.py"
    p.write_text(GOOD_RULE + "\n" + snippet + "\n")
    assert static_violations(p)


def fake_agent(tmp_path, body):
    script = tmp_path / "agent.py"
    script.write_text("import sys, pathlib\nP = pathlib.Path('harness/rules/proposed/gemm-relu__1')\n" + body)
    return [sys.executable, str(script)]


def test_propose_runs_agent_in_sandbox_then_gates(tmp_path):
    repo = make_repo(tmp_path / "repo")
    record_page_free_failure(repo)
    cmd = fake_agent(tmp_path, f"(P / 'rule.py').write_text({GOOD_RULE!r})\n"
                               "(P / 'PROPOSAL.md').write_text('rule_id: lane0-free-needs-syncwarp\\nprinciple: reuse waits for all users')\n")
    state = propose.run(repo, "gemm-relu/1", cmd, 60, tmp_path / "log.txt")
    assert state["state"] == "gated" and state["rule_id"] == "lane0-free-needs-syncwarp", state


def test_agent_may_not_edit_the_preserved_failure(tmp_path):
    repo = make_repo(tmp_path / "repo")
    record_page_free_failure(repo)
    cmd = fake_agent(tmp_path, f"(P / 'rule.py').write_text({GOOD_RULE!r})\n"
                               "(P / 'fixtures/bad/failure.cu').write_text('// trimmed until the rule matched')\n")
    state = propose.run(repo, "gemm-relu/1", cmd, 60, tmp_path / "log.txt")
    assert state["state"] == "agent_failed" and state["rc"] == 126
    assert "atomicAdd" in (repo / "harness/rules/proposed/gemm-relu__1/fixtures/bad/failure.cu").read_text()


def test_no_rule_proposal_keeps_failure_as_corpus(tmp_path):
    repo = make_repo(tmp_path / "repo")
    record_page_free_failure(repo)
    cmd = fake_agent(tmp_path, "(P / 'PROPOSAL.md').write_text('rule_id: NO_RULE\\nroot_cause: fp32 rounding')\n")
    assert propose.run(repo, "gemm-relu/1", cmd, 60, tmp_path / "log.txt")["state"] == "no_rule"
    assert (repo / "archive/failures/gemm-relu/1/kernel.cu").is_file()


def test_accept_installs_rule_and_fixtures_as_regressions(tmp_path):
    repo = make_repo(tmp_path)
    stage_proposal(repo, GOOD_RULE)
    state = propose.accept(repo, "gemm-relu/1", severity="error")
    assert state["state"] == "accepted"
    installed = repo / "harness/rules/active/lane0-free-needs-syncwarp.py"
    assert '"severity": "error"' in installed.read_text()
    fx = repo / "harness/rules/fixtures/lane0-free-needs-syncwarp"
    assert [p.name for p in (fx / "bad").iterdir()] == ["gemm-relu_1_failure.cu"]
    assert [p.name for p in (fx / "good").iterdir()] == ["gemm-relu_1_parent.cu"]
    assert propose.accept(repo, "gemm-relu/1")["state"] == "conflict"


def test_isolated_gate_survives_a_hanging_rule(tmp_path):
    repo = make_repo(tmp_path)
    pdir = stage_proposal(repo, GOOD_RULE.replace("def check(ctx):", "def check(ctx):\n    while True: pass"))
    report = gate_isolated(pdir / "rule.py", pdir / "fixtures", repo, timeout_s=5)
    assert not report["ok"] and "timed out" in report["error"]


# --------------------------------------------------------------------------- driver wiring

def driver_round(tmp_path, monkeypatch, source, result):
    monkeypatch.setattr(driver, "REPO", tmp_path)
    monkeypatch.setattr(driver, "ROUNDS_LOG", tmp_path / "archive/rounds.jsonl")
    cfg = driver.ProblemCfg("gemm-relu", "contest", "cuda", "problems/gemm-relu/solution/solution.cu", 100)
    cfg.dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / cfg.solution).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / cfg.solution).write_text(SEED.read_text())
    monkeypatch.setattr(driver, "render_prompt", lambda *a: "")
    monkeypatch.setattr(driver, "lint_file", lambda *a: {"ok": True})

    def agent(*args, candidate, **kwargs):
        candidate.write_text(source)
        (cfg.dir / "round_report.md").write_text("hypothesis: try\nfrom_insight: H0\npredicted_total_us: 10")
        return 0
    monkeypatch.setattr(driver, "run_agent", agent)
    monkeypatch.setattr(driver, "evaluate", result)
    monkeypatch.setattr(driver, "platform_eval", lambda *a: {"status": "PASSED"})  # 平台 Run 关卡
    monkeypatch.setattr(driver, "archive_feedback", lambda *a, **k: ("archive/evidence/x.json", "fb"))
    return driver.one_round(cfg, "fake", driver.State(), margin=.01, plateau_n=3, timeout_s=30)


def test_driver_blocks_rule_error_before_gpu(tmp_path, monkeypatch):
    bad = SEED.read_text().replace("    if (kh_role_math()) {", "    if (kh_role_math()) {\n        __syncthreads();")
    rec = driver_round(tmp_path, monkeypatch, bad, lambda *a: pytest.fail("rule error reached the evaluator"))
    assert rec["status"] == "Rule Error" and rec["reason"].startswith("syncthreads-in-role-branch: line")
    assert "failure" not in rec


def test_driver_preserves_wrong_answer_kernel(tmp_path, monkeypatch):
    changed = SEED.read_text().replace("fma4(acc[i][j], av[i], wv[j]);", "fma4(acc[i][j], av[i], av[j]);")
    rec = driver_round(tmp_path, monkeypatch, changed,
                       lambda *a: {"status": "Wrong Answer", "reason": "B=33,N=100,M=65: max diff 2.1"})
    assert rec["decision"] == "invalid" and rec["failure_novel"]
    kept = tmp_path / rec["failure"] / "kernel.cu"
    assert "av[i], av[j]" in kept.read_text() and "wv[j]" in (tmp_path / rec["failure"] / "diff.patch").read_text()
