"""A 轨（远程 H20）计时、校准、断线重试与无计数器反馈。"""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from harness.local.compiler import sass_instructions
from harness.loop import remote
from harness.loop.digest import digest
from harness.loop.driver import State, calibrate, headroom_lines, is_infra
from harness.loop.evaluation import run_evaluation
from harness.loop.feedback import sass_memory_summary


def test_screen_compares_against_champion_remeasured_in_same_call(monkeypatch):
    monkeypatch.delenv("HARNESS_PLATFORM_CONFIRM", raising=False)
    calls = []

    def measure(backend, source, role):
        calls.append(backend)
        # 冠军这次测出来 120（GPU 被别人占用变慢），候选 110：比这次的冠军快，应该送平台
        return {"status": "ACCEPTED", "total_us": 110, "reference_total_us": 120}

    result = run_evaluation("candidate", "incumbent", "local+platform", State(best_local_us=100), 0,
                            measure, nullcontext(), before_platform=lambda: calls.append("run"))
    assert calls == ["local", "run", "platform"]
    assert result["local_total_us"] == 110


def test_screen_rejects_candidate_slower_than_fresh_champion(monkeypatch):
    calls = []

    def measure(backend, source, role):
        calls.append(backend)
        return {"status": "ACCEPTED", "total_us": 95, "reference_total_us": 90}

    result = run_evaluation("candidate", "incumbent", "local+platform", State(best_local_us=100), 0,
                            measure, nullcontext())
    assert calls == ["local"] and result["screen_decision"] == "lose"


@pytest.fixture(autouse=True)
def fixed_limits(monkeypatch):
    """下限依赖全局实测数据；测试里固定成 3.6 TB/s、最小 kernel 2.8 μs。"""
    import time as _t
    from harness.loop import driver as _d
    monkeypatch.setattr(_d, "_LIMITS_CACHE", {"at": _t.time() + 1e9, "value": (3.6e6, 2.8)})


def test_headroom_ranks_by_remaining_microseconds():
    cfg = SimpleNamespace()
    bw = 4.023e6  # bytes per μs
    local = [
        {"name": "big", "median_us": 470, "min_bytes": int(268 * bw)},     # 下限 268
        {"name": "mid", "median_us": 45, "min_bytes": int(17 * bw)},       # 下限 17
    ]
    official = [{"name": "big", "runtime_us": 305}, {"name": "mid", "runtime_us": 29.5}]
    lines = headroom_lines(cfg, local, official)
    assert lines[0].startswith("- #1 mid") and "官方 29.50" in lines[0] and "还能省 10.50" in lines[0]
    assert lines[1].startswith("- #0 big") and "还能省 5.51" in lines[1] and "优先级低" in lines[1]


def test_calibration_flags_systematic_offset():
    official = [{"name": "a", "runtime_us": 305}, {"name": "b", "runtime_us": 2.9}]
    good = calibrate([{"name": "a", "median_us": 310}, {"name": "b", "median_us": 4.0}], official)
    bad = calibrate([{"name": "a", "median_us": 467}, {"name": "b", "median_us": 15.6}], official)
    assert good["ok"] and not bad["ok"] and "偏差大" in bad["summary"]


def test_infra_rounds_do_not_reach_the_agent():
    rounds = [
        {"decision": "keep", "total_us": 529, "change_class": "baseline", "backend": "platform"},
        {"decision": "invalid", "status": "DriverError", "backend": "local",
         "reason": "mux_client_request_session: read from master failed: Broken pipe"},
        {"decision": "infra", "status": "InfraError", "backend": "local", "reason": "unreachable"},
    ]
    assert is_infra(rounds[1]) and is_infra(rounds[2]) and not is_infra(rounds[0])
    text = digest(rounds)
    assert "Broken pipe" not in text and "unreachable" not in text


def test_sass_memory_widths_and_spills():
    dump = """
        Function : kern
        /*0010*/   LDG.E.128 R4, desc[UR4][R2.64] ;
        /*0020*/   LDG.E R8, desc[UR4][R6.64] ;
        /*0030*/   @P0 STG.E.128 desc[UR4][R2.64], R4 ;
        /*0040*/   STL [R1], R9 ;
    """
    sites = sass_instructions(dump)["kern"]
    assert sites["LDG.128"] == 1 and sites["LDG.32"] == 1 and sites["STG.128"] == 1 and sites["LDG"] == 2
    rows = sass_memory_summary({"kern": sites}, {"kern": {"registers": 102, "spill_store_bytes": 4}})
    assert "102 寄存器" in rows[0] and "local memory" in rows[0]


def test_remote_request_retries_connection_errors(monkeypatch):
    gpu = remote.RemoteGpu.__new__(remote.RemoteGpu)
    gpu.retry_s = 60
    attempts = []

    def once(request, timeout):
        attempts.append(1)
        if len(attempts) < 3:
            raise remote.RemoteUnavailable("ssh: connect to host x port 40005: Operation timed out")
        return {"ok": True}

    monkeypatch.setattr(gpu, "_once", once, raising=False)
    monkeypatch.setattr(gpu, "ensure_master", lambda: True, raising=False)
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    assert gpu.request({"action": "benchmark"}, 10) == {"ok": True} and len(attempts) == 3


def test_remote_gives_up_as_infra_not_candidate_failure(monkeypatch, tmp_path):
    gpu = remote.RemoteGpu.__new__(remote.RemoteGpu)
    gpu.retry_s, gpu.ncu_unavailable, gpu.bundle_id, gpu.env = 0, None, "0" * 64, {}

    def once(request, timeout):
        raise remote.RemoteUnavailable("Permission denied (publickey,password)")

    monkeypatch.setattr(gpu, "_once", once, raising=False)
    monkeypatch.setattr(gpu, "ensure_master", lambda: False, raising=False)
    source = tmp_path / "c.cu"
    source.write_text("x")
    cfg = SimpleNamespace(slug="softmax", lang="cuda", sanitizers=())
    assert gpu.evaluate(cfg, source)["status"] == "InfraError"


def test_timing_policy_defaults_to_solution_only(monkeypatch):
    torch = pytest.importorskip("torch")
    from harness.local.run import timing_policy
    monkeypatch.delenv("HARNESS_TIMING", raising=False)
    assert timing_policy()[0] == "kernel"


def test_submit_bar_uses_noise_floor_and_champion_spread(monkeypatch):
    from harness.loop.evaluation import submit_bar_us
    monkeypatch.setenv("HARNESS_SUBMIT_MIN_PCT", "0.3")   # 2026-11-26 起默认不设门槛；这里测可选门槛
    monkeypatch.setenv("HARNESS_SUBMIT_MIN_US", "0.5")
    monkeypatch.setenv("HARNESS_SUBMIT_USE_SPREAD", "1")
    assert submit_bar_us(540.0) == pytest.approx(1.62)            # 0.3%
    assert submit_bar_us(88.0) == pytest.approx(0.5)              # 绝对下限
    assert submit_bar_us(88.0, [87.0, 88.9]) == pytest.approx(1.9)  # 冠军重测波动更大时用波动


def test_default_submits_any_gain(monkeypatch):
    for k in ("HARNESS_SUBMIT_MIN_PCT", "HARNESS_SUBMIT_MIN_US", "HARNESS_SUBMIT_USE_SPREAD"):
        monkeypatch.delenv(k, raising=False)
    calls = []

    def measure(backend, source, role):
        calls.append(backend)
        return {"status": "ACCEPTED", "total_us": 539.7, "reference_total_us": 540.9}

    run_evaluation("c", "i", "local+platform", State(best_local_us=540.5), 0, measure, nullcontext())
    assert calls == ["local", "platform"]


def test_gain_below_noise_is_not_submitted(monkeypatch):
    monkeypatch.setenv("HARNESS_SUBMIT_MIN_PCT", "0.3")
    monkeypatch.setenv("HARNESS_SUBMIT_MIN_US", "0.5")
    monkeypatch.setenv("HARNESS_SUBMIT_USE_SPREAD", "1")
    calls = []

    def measure(backend, source, role):
        calls.append(backend)
        return {"status": "ACCEPTED", "total_us": 539.7, "reference_total_us": 540.9}   # 只快 1.2 μs

    st = State(best_local_us=540.5)
    result = run_evaluation("c", "i", "local+platform", st, 0, measure, nullcontext())
    assert calls == ["local"] and result["screen_decision"] == "tie"
    assert st.champion_samples == [540.9] and result["submit_bar_us"] == pytest.approx(1.6227)
