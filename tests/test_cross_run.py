"""Cross-run knowledge: experience graph (KOPE-style), reference generations (ForgeKernel-style),
and the platform arch probe."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from harness import probe, promote
from harness.experience import Budget, Graph, build, cases_from_rounds, record_round, retrieve
from harness.experience.cases import effect_label, thought_id
from harness.loop import driver

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "problems/gemm-relu/seeds/tma_pipeline.cu"
SOL = ROOT / "problems/gemm-relu/solution/solution.cu"


def cases(long_us, short_us):
    return [dict(name="ctx=32k", median_us=long_us), dict(name="ctx=1k", median_us=short_us)]


def write_rounds(repo, rows):
    (repo / "archive").mkdir(parents=True, exist_ok=True)
    (repo / "archive/rounds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def candidate(repo, slug, ts, text):
    p = repo / "archive/candidates" / slug / f"{ts}.cu"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def history(tmp_path):
    """Practice-contest run, then a formal-contest run that starts from the kept kernel."""
    s0 = candidate(tmp_path, "attn", "1", SOL.read_text())
    s1 = candidate(tmp_path, "attn", "2", SOL.read_text() + "// split KV 16 ways\n")
    s2 = candidate(tmp_path, "attn", "3", SOL.read_text() + "// split KV 32 ways\n")
    s3 = candidate(tmp_path, "attn", "4", SOL.read_text() + "// early page free\n")
    assert candidate(tmp_path, "attn", "5", SOL.read_text() + "// split KV 16 ways\n") == s1   # next run's baseline
    s4 = candidate(tmp_path, "attn", "6", SOL.read_text() + "// merge partials in smem\n")
    common = dict(slug="attn", lang="cuda", mode="local", status="Accepted")
    write_rounds(tmp_path, [
        dict(common, ts="1", contest="practice", scope="A", candidate_sha=s0, change_class="baseline", decision="keep",
             total_us=100, local_cases=cases(80, 20)),
        dict(common, ts="2", contest="practice", scope="A", candidate_sha=s1, parent_sha=s0, change_class="tiling",
             hypothesis="split KV into 16 segments for long contexts", decision="keep", total_us=86.0,
             local_cases=cases(64, 22)),
        dict(common, ts="3", contest="practice", scope="A", candidate_sha=s2, parent_sha=s1, change_class="tiling",
             hypothesis="split KV 32 ways", decision="discard", total_us=90.0, local_cases=cases(66, 24)),
        dict(common, ts="4", contest="practice", scope="A", candidate_sha=s3, parent_sha=s1, change_class="pipeline",
             hypothesis="free pages before the warp finishes", decision="invalid", status="Wrong Answer",
             reason="max diff 0.4", failure="archive/failures/attn/4"),
        dict(common, ts="5", contest="formal", scope="B", candidate_sha=s1, change_class="baseline", decision="keep",
             total_us=85.0, local_cases=cases(63, 22)),
        dict(common, ts="6", contest="formal", scope="B", candidate_sha=s4, parent_sha=s1, change_class="fusion",
             hypothesis="merge partial results in smem", decision="keep", total_us=80.0, local_cases=cases(59, 21)),
    ])
    return tmp_path, dict(s0=s0, s1=s1, s2=s2, s3=s3, s4=s4)


def graph_of(repo):
    rows = [json.loads(l) for l in (repo / "archive/rounds.jsonl").read_text().splitlines()]
    return Graph(cases_from_rounds(repo, rows))


def test_cases_follow_kope_schema_and_effect_labels(history):
    repo, s = history
    g = graph_of(repo)
    split = g.nodes["attn/2"]
    assert split.prev_case_id == "attn/1" and split.layer == "schedule" and split.correct is True
    assert split.speedup == pytest.approx(100 / 86, abs=1e-4) and split.step_ratio == pytest.approx(100 / 86, abs=1e-4)
    assert split.effect == "effective" and split.outcome == "effective"          # r >= 1.05
    assert split.case_speedups == {"ctx=32k": 1.25, "ctx=1k": pytest.approx(0.9091, abs=1e-4)}
    assert g.nodes["attn/3"].effect == "ineffective"                              # 86/90 = 0.956
    wrong = g.nodes["attn/4"]
    assert wrong.correct is False and wrong.effect is None and wrong.outcome == "incorrect" and wrong.speedup == 0.0
    assert g.nodes["attn/2"].thought_id == "tiling/split-kv-n-segments" == thought_id("tiling", "split KV into 32 segments")
    assert g.nodes["attn/5"].prev_case_id == "attn/2" and g.nodes["attn/5"].step_ratio == 1.0   # new run, same design
    assert g.nodes["attn/6"].prev_case_id == "attn/5" and g.nodes["attn/6"].effect == "effective"


@pytest.mark.parametrize("r,label", [(1.05, "effective"), (1.0, "partial"), (0.9999, "ineffective"),
                                     (0.85, "ineffective"), (0.8499, "negative")])
def test_effect_thresholds(r, label):
    assert effect_label(r) == label


def test_downstream_outcome_score_matches_paper(history):
    repo, s = history
    g = graph_of(repo)
    assert g.d("attn/3") == pytest.approx(86 / 90, abs=1e-3)                   # terminal: its own step ratio
    assert g.d("attn/4") == 0.0                                        # incorrect: a_v = 0
    d6 = g.d("attn/6")
    d5 = 0.5 * 1.0 + 0.5 * 0.7 * d6
    assert g.d("attn/5") == pytest.approx(d5, abs=1e-3)
    assert g.d("attn/2") == pytest.approx(0.5 * (100 / 86) + 0.5 * 0.7 * (g.d("attn/3") + 0 + d5), abs=1e-3)


def test_assembly_respects_bk_hot_and_caps(history):
    repo, s = history
    g = graph_of(repo)
    tight = Budget(window=10_000, system=2_000, generation=2_000, recency=1_000, warm_cap=300, cold_cap=100)
    rep = retrieve(g, operator="attn", lang="cuda", incumbent_sha=s["s4"], tags=set(), hot_tokens=4_000, budget=tight)
    assert rep["B_k"] == 5_000 and rep["feasible"] and rep["warm_tokens"] <= 300
    assert retrieve(g, operator="attn", lang="cuda", incumbent_sha=s["s4"], tags=set(), hot_tokens=5_001,
                    budget=tight) == dict(B_k=5_000, H=5_001, feasible=False, warm_tokens=0, cold_tokens=0, text="", cited=[])
    squeezed = retrieve(g, operator="attn", lang="cuda", incumbent_sha=s["s4"], tags=set(), hot_tokens=4_900,
                        budget=tight)                                  # B_k - H = 100 < Q_w
    assert squeezed["warm_tokens"] <= 100


def test_warm_context_crosses_runs_and_keeps_failure_modes(history):
    repo, s = history
    g = graph_of(repo)
    rep = retrieve(g, operator="attn", lang="cuda", incumbent_sha=s["s4"], tags=set(), hot_tokens=1_000, budget=Budget())
    text = rep["text"]
    assert "当前 incumbent 的血缘" in text and text.index("attn/2 ") < text.index("attn/6 ")   # practice -> formal
    assert "ctx=32k=1.25 " in text or "ctx=32k=1.25\n" in text or "ctx=32k=1.25" in text
    assert "### 算错的尝试（失败证据）" in text and "max diff 0.4" in text and "archive/failures/attn/4" in text
    assert "### 无效的决策" in text and "split KV 32 ways" in text
    assert "archive/candidates/attn/3.cu" in rep["cited"] and "archive/failures/attn/4" in rep["cited"]


def test_cold_transfer_needs_shared_mechanism_or_diagnosis(history):
    repo, s = history
    g = graph_of(repo)
    assert retrieve(g, operator="other", lang="cuda", incumbent_sha=None, tags={"tma"}, hot_tokens=0,
                    budget=Budget())["text"] == ""
    for c in g.nodes.values():
        c.tags = ["tma"]
    assert "其他算子中机制或瓶颈相同的经验" in retrieve(g, operator="other", lang="cuda", incumbent_sha=None,
                                                    tags={"tma"}, hot_tokens=0, budget=Budget())["text"]


def test_record_round_writes_case_and_journal_and_backfills(history):
    repo, s = history
    rows = [json.loads(l) for l in (repo / "archive/rounds.jsonl").read_text().splitlines()]
    new = dict(rows[-1], ts="7", candidate_sha=s["s4"], parent_sha=s["s4"], decision="discard", total_us=81.0,
               hypothesis="persistent CTAs", change_class="launch")
    with (repo / "archive/rounds.jsonl").open("a") as f:
        f.write(json.dumps(new) + "\n")
    c = record_round(repo, new, repo / "archive/rounds.jsonl")
    assert c.prev_case_id == "attn/6" and c.layer == "launch" and c.effect == "ineffective"
    assert len(list((repo / "archive/experience/cases/attn").glob("*.json"))) == 7      # 6 backfilled + 1
    journal = (repo / "archive/experience/journal/attn.md").read_text()
    assert "## attn/7  [ineffective]" in journal and "- strategy (launch / launch/persistent-ctas)" in journal
    assert build(repo).nodes["attn/7"].prev_case_id == "attn/6"                              # read back from files


# ----------------------------------------------------------------------------- promotion

class Cfg:
    slug, lang, contest = "gemm-relu", "cuda", "practice"


def test_promotion_chain_distills_measured_decisions(tmp_path):
    from harness.schedule import lower
    k0, k1, k2 = (tmp_path / f"k{i}.cu" for i in range(3))
    k0.write_text(SEED.read_text())
    k1.write_text(SEED.read_text() + "// tiny change\n")
    k2.write_text(SEED.read_text().replace('"stages": 3,', '"stages": 5,'))
    rec = lambda ts, total, c: dict(ts=ts, total_us=total, scope="A", backend="local", candidate_sha=ts,  # noqa: E731
                                    local_cases=c, hypothesis=f"h{ts}", change_class="pipeline")
    first = promote.promote(tmp_path, Cfg, rec("0", 100.0, cases(80, 20)), k0, lower(k0.read_text(), "cuda")[1])
    assert first == {"promoted": True, "generation": 0, "path": "archive/references/gemm-relu/g0"}
    noise = promote.promote(tmp_path, Cfg, rec("1", 99.0, cases(79, 20)), k1, lower(k1.read_text(), "cuda")[1])
    assert not noise["promoted"] and "within" in noise["reason"]
    second = promote.promote(tmp_path, Cfg, rec("2", 90.0, cases(68, 22)), k2, lower(k2.read_text(), "cuda")[1])
    assert second["generation"] == 1
    ref = json.loads((tmp_path / "archive/references/gemm-relu/g1/reference.json").read_text())
    v = ref["validated"]
    assert v["decision_changes"]["pipeline.ab"][0]["stages"] == 3 and v["decision_changes"]["pipeline.ab"][1]["stages"] == 5
    assert v["helped"] == ["ctx=32k"] and v["hurt"] == ["ctx=1k"]
    assert "fields changed together" in v["attribution"]                 # stages also changed smem / CTA bound
    ctx = promote.context(tmp_path, "gemm-relu")
    assert "第 1 代" in ctx and "helped=['ctx=32k']" in ctx and "架构决策可以推翻" in ctx
    other_scope = promote.promote(tmp_path, Cfg, dict(rec("3", 120.0, cases(90, 30)), scope="B"), k0, None)
    assert other_scope["promoted"] and other_scope["generation"] == 2    # new measurement scope starts its own base


def test_driver_promotes_kept_candidate(tmp_path, monkeypatch):
    from tests.test_evolve import driver_round
    monkeypatch.setattr(driver, "_git", lambda *a: None)
    faster = SEED.read_text() + "// faster\n"
    rec = driver_round(tmp_path, monkeypatch, faster,
                       lambda *a: {"status": "Accepted", "total_us": 50.0, "backend": "local",
                                   "cases": [dict(name="x", median_us=50.0)]})
    assert rec["decision"] == "keep" and rec["reference"]["promoted"]
    assert (tmp_path / "archive/references/gemm-relu/g0/kernel.cu").read_text() == faster


def test_cross_run_context_cites_concrete_sources(history, monkeypatch):
    repo, s = history
    (repo / "AGENTS.md").write_text("agent rules")
    monkeypatch.setattr(driver, "REPO", repo)
    monkeypatch.setattr(driver, "ROUNDS_LOG", repo / "archive/rounds.jsonl")
    parent = repo / "archive/candidates/attn/5.cu"
    cfg = driver.ProblemCfg("attn", "formal", "cuda", "problems/attn/solution/solution.cu", 100)
    files = []
    text = driver.cross_run_context(cfg, parent, set(), files, hot="round prompt")
    assert "经验图检索（KOPE" in text and Path("archive/candidates/attn/3.cu") in files
    cfg.context_window = 10
    assert "经验检索未注入" in driver.cross_run_context(cfg, parent, set(), [], hot="x" * 100)


# ---------------------------------------------------------------------------------- probe

def test_probe_wraps_any_entry_signature():
    src = 'extern "C" void solution(const float* __restrict__ a, int n, float out[], size_t m) { work(a, n, out, m); }'
    out = probe.inject(src)
    assert 'static void kh_probe_inner_solution(const float* __restrict__ a' in out
    assert "kh_probe_inner_solution(a, n, out, m);" in out and out.count('extern "C" void solution(') == 1
    with pytest.raises(ValueError):
        probe.inject(src + src)


STDOUT = """sample check ok
KH_PROBE host nvcc=13.0.88 arch_list=900 cplusplus=201703 rdc=0
KH_PROBE device name="NVIDIA H20" cc=9.0 sms=78 runtime=13000 driver=13000
KH_PROBE func binary_version=90 ptx_version=90 regs=8
KH_PROBE kernel status=cudaSuccess cuda_arch=900 feat_sm90_all={feat} arch_specific={spec} family_specific=0 wgmma_fence_ran={feat}
"""


@pytest.mark.parametrize("feat,status", [("1", "certified"), ("0", "refuted")])
def test_probe_report_becomes_certified_facts(tmp_path, feat, status):
    report = probe.parse(STDOUT.format(feat=feat, spec=900 if feat == "1" else 0))
    assert report["device"]["name"] == "NVIDIA H20" and report["host"]["nvcc"] == "13.0.88"
    facts = {f["id"]: f for f in probe.facts(report, contest="c", problem="p")}
    f = facts["platform.sm90a_feature_in_running_code"]
    assert f["status"] == status and any("feat_sm90_all=" + feat in e for e in f["evidence"])
    kb = tmp_path / "facts.json"
    probe.merge(kb, list(facts.values()))
    merged = {x["id"]: x for x in probe.merge(kb, probe.facts(probe.parse(STDOUT.format(feat="1", spec=900)), contest="c", problem="p"))}
    assert merged["platform.sm90a_feature_in_running_code"]["status"] == "certified"
    assert len(merged["platform.sm90a_feature_in_running_code"]["history"]) == 1


def test_missing_report_is_recorded_as_refuted():
    (f,) = probe.facts(probe.parse("Compile Error"), contest="c", problem="p")
    assert f["id"] == "platform.probe_ran" and f["status"] == "refuted"


NVCC = shutil.which("nvcc")


@pytest.mark.skipif(not NVCC, reason="nvcc not on PATH")
@pytest.mark.parametrize("flags", [["-arch=sm_90"], ["-arch=sm_90a"], ["-gencode", "arch=compute_90a,code=sm_90a"]])
def test_probe_builds_under_every_plausible_platform_flag(tmp_path, flags):
    f = tmp_path / "probe.cu"
    f.write_text(probe.inject(SOL.read_text()))
    p = subprocess.run([NVCC, *flags, "-c", str(f), "-o", str(tmp_path / "p.o")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-800:]
