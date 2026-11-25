"""ForgeKernel workflow on this repo: upstream modules reused as-is, prompts bound, milestone
progress, M0 freeze, teacher distill/diagnose/patch with a scripted agent, KB retrieval."""
import json
from pathlib import Path
import shutil
import sys

import pytest

import harness.forge as forge
from harness.forge import kb, prompts, state, teacher
from harness.loop import driver

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("fixtures") / "forge_milestone.md"
SEED = ROOT / "problems/gemm-relu/seeds/tma_pipeline.cu"


class Cfg:
    slug, lang, contest = "demo", "cuda", "c"


def test_upstream_modules_are_vendored_unmodified():
    up = ROOT / "vendor/forgekernel"
    assert (up / "LICENSE").read_text().startswith("\n                                 Apache License") or "Apache License" in (up / "LICENSE").read_text()
    assert forge.validate_milestone(FIXTURE.read_text(), authoring=True) == []
    assert forge.kb_lint.lint_kb_dir(up / "hw_kb/cutedsl/sm90") == []
    assert "b2c8ae8510e02c28576808910a6b8827721ab7dc" in (up / "UPSTREAM.md").read_text()


@pytest.mark.parametrize("role", list(prompts.PROMPTS))
@pytest.mark.parametrize("lang", ["cuda", "cute"])
def test_every_teacher_prompt_renders_with_all_tokens_bound(role, lang):
    cfg = type("C", (), {"slug": "demo", "lang": lang})
    oracle = [ROOT / "vendor/forgekernel/kernels/gemm/fp8_gemm/h100/kernel.py"]
    b = prompts.bindings(cfg, oracle=oracle, milestone=ROOT / "problems/demo/milestone.md")
    text = prompts.render(role, cfg, b, "write X")
    assert text.startswith("# 适配说明")
    if "{ORACLE}" in prompts.template_path(role, lang).read_text():
        assert "vendor/forgekernel/kernels/gemm/fp8_gemm/h100/kernel.py" in text
    assert not prompts.tokens_in(text.split("---", 1)[1]) - {"PAD"}        # nothing left unbound
    assert "## 本轮输出\nwrite X" in text


# ------------------------------------------------------------------------ tmp repo fixture

@pytest.fixture
def repo(tmp_path, monkeypatch):
    for d in ("vendor/forgekernel/meta", "vendor/forgekernel/hw_kb", "vendor/forgekernel/docs"):
        shutil.copytree(ROOT / d, tmp_path / d)
    for f in ("vendor/forgekernel/meta_milestone.md", "vendor/forgekernel/LICENSE", "vendor/forgekernel/NOTICE", "AGENTS.md"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, tmp_path / f)
    (tmp_path / "problems/demo/solution").mkdir(parents=True)
    shutil.copyfile(SEED, tmp_path / "problems/demo/solution/solution.cu")
    oracle = tmp_path / "oracle/attn.py"
    oracle.parent.mkdir()
    oracle.write_text("def kernel():\n    tile_rows_per_cta_and_the_whole_pipeline_setup = configure(128, 2, roles='p+2c')\n")
    for mod in (state, teacher, prompts):
        monkeypatch.setattr(mod, "REPO", tmp_path)
    for mod in (teacher, prompts):
        monkeypatch.setattr(mod, "VENDOR", tmp_path / "vendor/forgekernel")
    return tmp_path


def fake_agent(repo, script: str):
    """A teacher that edits files in its sandbox; `out` = the backticked paths after '## 本轮输出'."""
    f = repo / "agent.py"
    f.write_text("import re, sys, pathlib\nprompt = sys.argv[1]\n"
                 "out = re.findall(r'`([^`]+)`', prompt.split('## 本轮输出', 1)[1])\n" + script)
    (repo / "harness/loop").mkdir(parents=True, exist_ok=True)
    (repo / "harness/loop/agents.toml").write_text("[fake]\ncmd = " + json.dumps([sys.executable, str(f), "{prompt}"]))


def write_milestone(repo, text=None):
    p = repo / "problems/demo/milestone.md"
    p.write_text(text or FIXTURE.read_text())
    return p


# ---------------------------------------------------------------------------- progress

def test_ready_context_and_progress(repo):
    write_milestone(repo)
    state.reset("demo", oracle=["oracle/attn.py"], version=1)
    assert state.ready("demo") == ["D0.1"]
    ctx = state.context("demo")
    assert "本轮实现 **D0.1**" in ctx and "milestone_decision: D0.1" in ctx and "CTA tile and warp roles" in ctx
    assert "D0.2 K/V" not in ctx                                   # only the next row, verbatim
    cand = repo / "problems/demo/solution/solution.cu"
    slower = state.record("demo", dict(ts="1", decision_id="D0.1", decision="discard", status="Accepted", total_us=900.0),
                          cand, None)
    assert slower["branch"] == "problems/demo/solution/solution.cu"   # correct but slower: the milestone branch
    assert state.ready("demo") == ["D0.2"]
    wrong = state.record("demo", dict(ts="2", decision_id="D0.2", decision="invalid", status="Wrong Answer"), cand, None)
    assert wrong["correct"] is False and state.load("demo")["decisions"]["D0.2"]["status"] == "pending"


def test_m0_gate_freezes_architecture_and_rejects_changes(repo):
    from harness.schedule import lower
    write_milestone(repo)
    state.reset("demo", oracle=[], version=1)
    _, sch = lower(SEED.read_text(), "cuda")
    cand = repo / "problems/demo/solution/solution.cu"
    state.record("demo", dict(ts="1", decision_id="D0.1", decision="keep", status="Accepted", total_us=700.0), cand, sch)
    out = state.record("demo", dict(ts="2", decision_id="D0.2", decision="keep", status="Accepted", total_us=450.0), cand, sch)
    assert out["gates"] == {"M0": "PASS"} and out["frozen_m0"]
    assert state.load("demo")["branch"] is None
    assert state.check_frozen("demo", sch) is None
    _, deeper = lower(SEED.read_text().replace('"stages": 3,', '"stages": 4,'), "cuda")
    reason = state.check_frozen("demo", deeper)
    assert reason.startswith("M0 frozen") and "pipeline.ab" in reason
    assert "M0 已通过 Gate 并冻结" in state.context("demo")


def test_gate_fail_does_not_freeze(repo):
    write_milestone(repo)
    state.reset("demo", oracle=[], version=1)
    cand = repo / "problems/demo/solution/solution.cu"
    for ts, did in (("1", "D0.1"), ("2", "D0.2")):
        out = state.record("demo", dict(ts=ts, decision_id=did, decision="keep", status="Accepted", total_us=800.0), cand, {"plan": {}})
    assert out["gates"] == {"M0": "FAIL"} and not state.load("demo")["frozen_m0"]


def test_needs_teacher_on_exhausted_graph_and_plateau(repo):
    write_milestone(repo)
    s = state.reset("demo", oracle=[], version=1)
    assert state.needs_teacher("demo", no_gain_rounds=0, plateau=3, best_us=900.0) is None
    for d in s["decisions"].values():
        d["status"] = "done"
    state.save("demo", s)
    assert state.needs_teacher("demo", no_gain_rounds=0, plateau=3, best_us=900.0) == "decision graph exhausted below target"
    assert state.needs_teacher("demo", no_gain_rounds=0, plateau=3, best_us=250.0) is None   # target 0.30 ms met


# ------------------------------------------------------------------------------ teacher

def test_distill_reprompts_on_schema_violations_then_resets_progress(repo):
    good = FIXTURE.read_text()
    fake_agent(repo, f"""
p = pathlib.Path(out[0])
if '未通过格式校验' in prompt:
    p.write_text({good!r})
else:
    p.write_text('# demo milestone\\n## 0. x\\n')
""")
    res = teacher.distill(Cfg, "fake", str(repo / "oracle/attn.py"), timeout_s=60)
    assert res["ok"] and res["decisions"] == ["D0.1", "D0.2", "D1.1"] and res["version"] == 1
    s = state.load("demo")
    assert s["oracle"] == ["oracle/attn.py"] and all(d["status"] == "pending" for d in s["decisions"].values())
    meta = (repo / "problems/demo/forge/meta_trajectory.jsonl").read_text()
    assert '"step": "distill"' in meta


def test_distill_rejects_oracle_code_in_milestone(repo):
    leaked = FIXTURE.read_text().replace("## Worked Example",
        "## Worked Example\ntile_rows_per_cta_and_the_whole_pipeline_setup = configure(128, 2, roles='p+2c')\n")
    fake_agent(repo, f"pathlib.Path(out[0]).write_text({leaked!r})\n")
    res = teacher.distill(Cfg, "fake", str(repo / "oracle/attn.py"), timeout_s=60)
    assert not res["ok"] and any(v.startswith("L0: line copied verbatim") for v in res["violations"])


def test_student_never_receives_the_oracle(repo, monkeypatch):
    """L0: the teacher's session gets the oracle; the student's context gets the milestone and KB only."""
    write_milestone(repo)
    state.reset("demo", oracle=["oracle/attn.py"], version=1)
    assert "oracle/attn.py" in teacher._inputs("demo", [repo / "oracle/attn.py"])
    monkeypatch.setattr(driver, "REPO", ROOT)
    monkeypatch.setattr(driver, "ROUNDS_LOG", repo / "no-rounds.jsonl")
    cfg = driver.ProblemCfg("demo", "c", "cuda", "problems/gemm-relu/solution/solution.cu", 100)
    files = []
    text = driver.cross_run_context(cfg, SEED, {"tma", "pipeline"}, files, query_extra=state.context("demo"))
    assert files and all("hw_kb/cutedsl/sm90" in str(f) or str(f).startswith("docs/") for f in files)
    assert "oracle" not in text and "kernels/" not in "".join(map(str, files))


def test_diagnose_patch_invalidates_downstream_and_reopens_m0(repo):
    write_milestone(repo)
    s = state.reset("demo", oracle=["oracle/attn.py"], version=1)
    for did, ts in (("D0.1", "1"), ("D0.2", "2"), ("D1.1", "3")):
        s["decisions"][did].update(status="done", ts=ts)
    s["frozen_m0"] = {"tile": [64, 64, 32]}
    s["gates"] = {"M0": {"perf": "PASS"}}
    state.save("demo", s)
    fake_agent(repo, """
if out[0].endswith('diagnosis.md'):
    pathlib.Path(out[0]).write_text('cause_class: G1\\npatch_kind: structural\\npatch_direction: 3-stage ring\\ndeficient_locus: D0.2\\n')
else:
    m = pathlib.Path(out[0]); m.write_text(m.read_text().replace('2-stage K/V ring', '3-stage K/V ring'))
    pathlib.Path(out[1]).write_text('patch_class: structural\\nchanged_entries: [D0.2]\\n')
""")
    res = teacher.diagnose_and_patch(Cfg, "fake", best_us=420.0, timeout_s=60, reason="plateau")
    assert res["ok"] and res["patched"] and res["changed"] == ["D0.2"]
    assert res["invalidated"] == ["D0.2", "D1.1"] and res["m0_reopened"]
    s = state.load("demo")
    assert [s["decisions"][d]["status"] for d in ("D0.1", "D0.2", "D1.1")] == ["done", "pending", "pending"]
    assert s["frozen_m0"] is None and s["version"] == 2 and state.ready("demo") == ["D0.2"]
    rows = [json.loads(l) for l in (repo / "problems/demo/forge/meta_trajectory.jsonl").read_text().splitlines()]
    assert rows[-1]["result"] == "pending" and rows[-1]["cause_class"] == "G1"
    teacher._meta_trajectory_file("demo", best_us=430.0)          # no improvement since the patch
    rows = [json.loads(l) for l in (repo / "problems/demo/forge/meta_trajectory.jsonl").read_text().splitlines()]
    assert rows[-1]["result"] == "REVERT_PATCH"


def test_failed_patch_restores_the_milestone(repo):
    before = write_milestone(repo).read_text()
    state.reset("demo", oracle=[], version=1)
    fake_agent(repo, """
if out[0].endswith('diagnosis.md'):
    pathlib.Path(out[0]).write_text('cause_class: G2\\npatch_kind: additive\\n')
else:
    pathlib.Path(out[0]).write_text('# broken\\n')
""")
    res = teacher.diagnose_and_patch(Cfg, "fake", best_us=None, timeout_s=60)
    assert not res["ok"] and res["restored"]
    assert (repo / "problems/demo/milestone.md").read_text() == before


# ----------------------------------------------------------------------------------- KB

def test_kb_retrieval_matches_mechanisms_within_budget():
    terms = kb.query_terms("pipeline tma", "latency", "D0.2 K/V pipeline depth mbarrier ring")
    text, cited = kb.retrieve(terms, 600)
    assert cited and all(c.startswith("vendor/forgekernel/hw_kb/cutedsl/sm90/") for c in cited)
    assert "H20 上未复核" in text
    from harness.experience import tokens
    assert tokens(text) <= 600
    assert kb.retrieve(set(), 600) == ("", [])


def test_driver_rejects_m0_change_before_gpu(tmp_path, monkeypatch):
    from tests.test_evolve import driver_round
    monkeypatch.setattr(state, "REPO", tmp_path)
    (tmp_path / "problems/gemm-relu").mkdir(parents=True)
    (tmp_path / "problems/gemm-relu/milestone.md").write_text(FIXTURE.read_text())
    s = state.reset("gemm-relu", oracle=[], version=1)
    from harness.promote import decisions
    from harness.schedule import lower
    s["frozen_m0"] = {k: v for k, v in decisions(lower(SEED.read_text(), "cuda")[1]).items()
                      if k in state.M0_KEYS or k.startswith("pipeline.")}
    state.save("gemm-relu", s)
    changed = SEED.read_text().replace('"stages": 3,', '"stages": 4,')
    monkeypatch.setattr(driver, "_git", lambda *a: None)
    rec = driver_round(tmp_path, monkeypatch, changed, lambda *a: pytest.fail("frozen M0 change reached the GPU"))
    assert rec["status"] == "M0 Frozen" and "pipeline.ab" in rec["reason"]
