"""大卡模拟 H20：编译参数、SM 数谎报头文件、远端自检决策、校准统计。"""
import json
from pathlib import Path

from harness.local import emu_h20
from harness.loop import calibrate_emu


def test_nvcc_flags_only_when_emulating(monkeypatch, tmp_path):
    monkeypatch.setenv("HARNESS_EMU_CACHE", str(tmp_path))
    monkeypatch.delenv("HARNESS_EMULATE_SMS", raising=False)
    assert emu_h20.nvcc_flags() == []
    monkeypatch.setenv("HARNESS_EMULATE_SMS", "78")
    flags = emu_h20.nvcc_flags()
    assert flags[0] == "-include" and Path(flags[1]).read_text() == emu_h20.HEADER and "-DKH_EMULATE_SMS=78" in flags


def test_header_and_kernel_source_shape():
    assert "#define cudaDeviceGetAttribute kh_cudaDeviceGetAttribute_" in emu_h20.HEADER
    assert "#undef cudaGetDeviceProperties" in emu_h20.HEADER   # CUDA 12+ 里它本身是 _v2 宏
    src = emu_h20.CU_SOURCE
    assert "__launch_bounds__(1024, 1)" in src and "cudaStreamNonBlocking" in src
    assert "hold_ns" in src and "__nanosleep" in src   # 自带超时、空转不占带宽


class FakeGpu:
    def __init__(self, runtime, check):
        self.runtime, self.env, self._check, self.calls = runtime, {}, check, []

    def emu_check(self, target):
        self.calls.append(target)
        return self._check


def test_setup_emulation_auto_on_big_gpu(monkeypatch):
    from harness.loop.remote import RemoteGpu
    monkeypatch.delenv("HARNESS_EMULATE_SMS", raising=False)
    gpu = FakeGpu({"device": "NVIDIA H100 80GB HBM3", "sm_count": 132}, {"ok": True, "sms_with_emulation": 78})
    info = RemoteGpu.setup_emulation(gpu)
    assert info["enabled"] and gpu.env["HARNESS_EMULATE_SMS"] == "78" and gpu.calls == [78]
    h20 = FakeGpu({"device": "NVIDIA H20", "sm_count": 78}, {"ok": True})
    assert RemoteGpu.setup_emulation(h20) is None and not h20.calls
    bad = FakeGpu({"device": "NVIDIA H100", "sm_count": 132}, {"ok": False, "sms_with_emulation": 96})
    info = RemoteGpu.setup_emulation(bad)
    assert not info["enabled"] and "HARNESS_EMULATE_SMS" not in bad.env
    monkeypatch.setenv("HARNESS_EMULATE_SMS", "0")
    off = FakeGpu({"device": "NVIDIA H100", "sm_count": 132}, {"ok": True})
    assert RemoteGpu.setup_emulation(off) is None and not off.calls


def test_pairwise_agreement_ignores_noise_pairs():
    value, n = calibrate_emu.pairwise_agreement([100, 100.2, 110, 120], [50, 49, 56, 54])
    # (100,100.2) 差 0.2% 算噪声；其余 5 对里 (110,120) 方向相反
    assert n == 5 and abs(value - 0.8) < 1e-9


def test_submissions_dedupe_and_summary(tmp_path):
    (tmp_path / "archive/candidates/p").mkdir(parents=True)
    for name in ("a", "b", "c"):
        (tmp_path / f"archive/candidates/p/{name}.cu").write_text(name)
    rows = [
        {"problem": "p", "cmd": "submit", "status": "ACCEPTED", "total_us": "90", "code_sha256": "a",
         "file": "/Users/x/repo/archive/candidates/p/a.cu", "cases": "[{'name': 'n1', 'runtime_us': 40.0}, {'name': 'n2', 'runtime_us': 50.0}]"},
        {"problem": "p", "cmd": "submit", "status": "ACCEPTED", "total_us": "91", "code_sha256": "a",
         "file": "/Users/x/repo/archive/candidates/p/a.cu", "cases": []},
        {"problem": "p", "cmd": "submit", "status": "ACCEPTED", "total_us": "100", "code_sha256": "b",
         "file": "/Users/x/repo/archive/candidates/p/b.cu", "cases": [{"name": "n1", "runtime_us": 45.0}, {"name": "n2", "runtime_us": 55.0}]},
        {"problem": "p", "cmd": "submit", "status": "ACCEPTED", "total_us": "120", "code_sha256": "c",
         "file": "/Users/x/repo/archive/candidates/p/c.cu", "cases": []},
        {"problem": "p", "cmd": "run", "status": "PASSED", "total_us": "1", "file": "x"},
    ]
    (tmp_path / "archive/platform_results.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    subs = calibrate_emu.submissions("p", tmp_path)
    assert [s["sha"] for s in subs] == ["a", "b", "c"] and subs[0]["totals"] == [90.0, 91.0]
    subs[0].update(measured_us=80.0, measured_cases={"n1": 36.0, "n2": 44.0})
    subs[1].update(measured_us=88.0, measured_cases={"n1": 40.0, "n2": 48.0})
    subs[2].update(measured_us=105.0, measured_cases={})
    calibrate_emu.REPO = tmp_path
    summary = calibrate_emu.summarize(subs)
    assert summary["agreement"] == 1.0 and summary["pairs"] == 3 and "可以当 A 轨" in summary["verdict"]
    assert summary["case_ratio_official_over_measured"]["n1"] == round((40 / 36 + 45 / 40) / 2, 3)
    assert summary["platform_noise_us"] == 1.0
    assert calibrate_emu.spread_pick(list(range(10)), 4) == [0, 3, 6, 9]
