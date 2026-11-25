"""2026-11-25 token 事故的回归测试：平台提升不能因复测去重被丢；启动时找回最快已验证候选；简单任务走便宜档。"""
import hashlib
import json
from pathlib import Path

from harness.loop import driver
from harness.loop.evaluation import run_evaluation


class _St:
    best_total_us = 10310.0
    best_local_us = None


def test_platform_improvement_is_not_resubmitted(monkeypatch):
    monkeypatch.delenv("HARNESS_PLATFORM_CONFIRM", raising=False)
    calls = []

    def measure(worker, file, role):
        calls.append(role)
        return {"status": "ACCEPTED", "total_us": 2980.0, "submission_id": "same"}

    from contextlib import nullcontext
    res = run_evaluation("f.cu", "p.cu", "platform", _St(), 0.02, measure, nullcontext())
    assert calls == ["candidate"]
    assert res["status"] == "ACCEPTED" and res["total_us"] == 2980.0


def test_agent_template_tiers():
    hard = driver.agent_template("claude")
    easy = driver.agent_template("claude", "easy")
    assert "opus" in hard and "sonnet" in easy
    assert 'model_reasoning_effort="low"' in driver.agent_template("codex", "easy")
    # 没有 @easy 条目的 agent 退回难任务模板
    assert driver.agent_template("claude-scout", "easy") == driver.agent_template("claude-scout")


def test_adopt_best_platform(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "REPO", tmp_path)
    monkeypatch.setattr(driver, "ROUNDS_LOG", tmp_path / "archive/rounds.jsonl")
    monkeypatch.setattr(driver, "lint_file", lambda cfg, f=None: {"ok": True})
    monkeypatch.setattr(driver, "_git", lambda *a: "")
    monkeypatch.setattr(driver, "measurement_scope", lambda *a: "platform")
    sol = tmp_path / "problems/mp/solution/solution.cu"
    sol.parent.mkdir(parents=True)
    sol.write_text("slow")
    arch = tmp_path / "archive/candidates/mp"
    arch.mkdir(parents=True)
    (arch / "111.cu").write_text("fast")
    (arch / "222.cu").write_text("faster-but-wrong")
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()

    class Cfg:
        slug, contest, lang, solution = "mp", "c", "cuda", "problems/mp/solution/solution.cu"

    st = driver.State(recent=[
        {"slug": "mp", "contest": "c", "mode": "platform", "status": "ACCEPTED", "total_us": 10310.0,
         "candidate_sha": sha("slow"), "ts": "000"},
        {"slug": "mp", "contest": "c", "mode": "platform", "status": "Unconfirmed",
         "reason": "missing distinct submission IDs", "total_us": 2980.0, "points": 1364.9,
         "candidate_sha": sha("fast"), "ts": "111"},
        {"slug": "mp", "contest": "c", "mode": "platform", "status": "WRONG_ANSWER", "total_us": 900.0,
         "candidate_sha": sha("faster-but-wrong"), "ts": "222"},
    ])
    assert driver.adopt_best_platform(Cfg, st, sol)
    assert sol.read_text() == "fast" and st.best_total_us == 2980.0
    row = json.loads((tmp_path / "archive/rounds.jsonl").read_text().splitlines()[-1])
    assert row["status"] == "ACCEPTED" and row["candidate_sha"] == sha("fast")
    # 第二次启动：已经是最快版本，不再动
    assert not driver.adopt_best_platform(Cfg, st, sol)


def test_lean_block_without_gpu(monkeypatch):
    monkeypatch.setattr(driver, "has_local_gpu", lambda: False)
    monkeypatch.delenv("HARNESS_FULL_TOOLS", raising=False)

    class Cfg:
        slug = "mp"
    text = driver.lean_block(Cfg)
    assert "harness.local" in text and "skills" in text
    monkeypatch.setattr(driver, "has_local_gpu", lambda: True)
    assert driver.lean_block(Cfg) == ""
