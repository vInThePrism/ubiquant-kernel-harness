from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness.loop.champion import official_champion
from harness.loop.driver import State
from harness.loop.evaluation import run_evaluation
from harness.loop.remote import RemoteGpu


@pytest.mark.parametrize(("target_keeps", "full_us", "expected"), [
    (False, 80, ["target"]),
    (True, 110, ["target", "local"]),
    (True, 100, ["target", "local"]),
    (True, 99.55, ["target", "local", "run", "platform"]),
    (True, 80, ["target", "local", "run", "platform"]),
])
def test_screen_before_platform(monkeypatch, target_keeps, full_us, expected):
    monkeypatch.delenv("HARNESS_PLATFORM_CONFIRM", raising=False)
    monkeypatch.setenv("HARNESS_SUBMIT_MIN_PCT", "0")   # 这里只测流程顺序，不测噪声门槛
    monkeypatch.setenv("HARNESS_SUBMIT_MIN_US", "0")
    calls = []

    def measure(backend, source, role):
        calls.append(backend)
        return {"status": "ACCEPTED", "total_us": full_us}

    def targeted():
        calls.append("target")
        return {"status": "ACCEPTED", "screen_decision": "keep" if target_keeps else "lose"}

    run_evaluation("candidate", "incumbent", "local+platform", State(best_local_us=100),
                   .01, measure, nullcontext(), targeted=targeted,
                   before_platform=lambda: calls.append("run"))
    assert calls == expected


def test_cached_bundle_and_reply_are_bound_to_source(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    candidate = tmp_path / "candidate.cu"
    candidate.write_text("candidate")
    calls = []

    def request(worker, payload, timeout):
        calls.append(payload)
        if payload["action"] == "probe":
            return {"runtime": {"device": "NVIDIA H20"}}
        if "bundle" not in payload:
            return {"status": "bundle-missing"}
        return {"source_sha": "wrong", "result": {"status": "Accepted"}}

    monkeypatch.setattr(RemoteGpu, "request", request)
    first = RemoteGpu("gpu", "python3", repo, "gemm-relu")
    second = RemoteGpu("gpu", "python3", repo, "gemm-relu")
    assert first.bundle_id == second.bundle_id
    cfg = SimpleNamespace(slug="gemm-relu", lang="cuda", sanitizers=())
    result = first.evaluate(cfg, candidate, case_index=3)
    assert calls[-1]["case_index"] == 3
    assert calls[-1]["source_sha"] == hashlib.sha256(candidate.read_bytes()).hexdigest()
    assert result["status"] == "DriverError"


def test_champion_recovered_from_official_evidence(tmp_path):
    cfg = SimpleNamespace(slug="softmax", contest="practice-x", lang="cuda",
                          dir=tmp_path / "problems/softmax")
    cfg.dir.mkdir(parents=True)
    incumbent = cfg.dir / "solution.cu"
    incumbent.write_text("seed")
    best = cfg.dir / "winner.cu"
    best.write_text("winner")
    ledger = tmp_path / "archive/platform_results.jsonl"
    ledger.parent.mkdir()
    row = dict(cmd="submit", contest=cfg.contest, problem=cfg.slug, lang=cfg.lang,
               status="ACCEPTED", total_us=42, file=str(best.relative_to(tmp_path)),
               code_sha256=hashlib.sha256(best.read_bytes()).hexdigest()[:16])
    ledger.write_text(json.dumps(row) + "\n")
    assert official_champion(tmp_path, cfg, incumbent) == (row, best)
    best.write_text("changed")
    with pytest.raises(ValueError, match="no matching archived source"):
        official_champion(tmp_path, cfg, incumbent)


def test_invalid_history_cannot_replace_official_champion(tmp_path):
    cfg = SimpleNamespace(slug="softmax", contest="practice-x", lang="cuda",
                          dir=tmp_path / "problems/softmax")
    cfg.dir.mkdir(parents=True)
    incumbent = cfg.dir / "solution.cu"
    incumbent.write_text("champion")
    sha = hashlib.sha256(incumbent.read_bytes()).hexdigest()
    official = dict(contest=cfg.contest, problem=cfg.slug, lang=cfg.lang, status="ACCEPTED",
                    total_us=50, source_sha=sha, points=1000, submission_id="original")
    (cfg.dir / "official_baseline.json").write_text(json.dumps(official))
    same = dict(contest=cfg.contest, slug=cfg.slug, lang=cfg.lang, status="ACCEPTED",
                candidate_sha=sha, backend="platform", ts="1", total_us=50)
    invalid = {**same, "decision": "invalid", "total_us": 1}
    rounds = tmp_path / "archive/rounds.jsonl"
    rounds.parent.mkdir()
    rounds.write_text(json.dumps(same) + "\n" + json.dumps(invalid) + "\n")
    assert official_champion(tmp_path, cfg, incumbent) == (official, incumbent)


def test_failing_remote_baseline_stops_before_platform(tmp_path, monkeypatch):
    from harness.loop import driver

    monkeypatch.setattr(driver, "REPO", tmp_path)
    cfg = driver.ProblemCfg("softmax", "practice-x", "cuda", "problems/softmax/solution.cu", 1)
    cfg.dir.mkdir(parents=True)
    solution = tmp_path / cfg.solution
    solution.write_text("champion")
    (cfg.dir / "official_baseline.json").write_text(json.dumps(dict(
        contest=cfg.contest, problem=cfg.slug, lang=cfg.lang, status="ACCEPTED", total_us=50,
        source_sha=hashlib.sha256(solution.read_bytes()).hexdigest(),
    )))
    monkeypatch.setattr(driver, "lint_file", lambda *args: {"ok": True})
    monkeypatch.setattr(driver, "local_eval", lambda *args: {"status": "Wrong Answer"})
    monkeypatch.setattr(driver, "eval_lock", lambda *args: nullcontext())
    monkeypatch.setattr(driver, "platform_eval", lambda *args: pytest.fail("called platform"))
    with pytest.raises(SystemExit, match="official champion cannot be benchmarked"):
        driver.baseline(cfg, "local+platform", State())
    assert solution.read_text() == "champion"
