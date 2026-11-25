"""开源强参考：兜底选择、许可证识别、refs.toml 往返、学生可见范围（ForgeKernel L0）。不联网。"""
from pathlib import Path

from harness import refs
from harness.loop import driver


def test_keyword_fallback_always_has_a_seed():
    picked = refs.keyword_pick("matrix-power", "Compute A^n, float32 matmul of square matrices")
    assert picked[0]["role"] == "seed" and picked[0]["repo"] == "siboehm/SGEMM_CUDA"
    attn = refs.keyword_pick("sink_attention", "attention forward with softmax sink, bf16 gqa")
    assert any(r["role"] == "oracle" and "flash-attention" in r["repo"] for r in attn)


def test_license_detection(tmp_path):
    (tmp_path / "LICENSE").write_text("MIT License\n\nPermission is hereby granted, free of charge, ...")
    assert refs.detect_license(tmp_path) == "MIT"
    (tmp_path / "LICENSE").write_text("Apache License\nVersion 2.0")
    assert refs.detect_license(tmp_path) == "Apache-2.0"
    (tmp_path / "LICENSE").unlink()
    assert refs.detect_license(tmp_path) == "NONE"


def test_refs_roundtrip_and_l0_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(refs, "REPO", tmp_path)
    monkeypatch.setattr(refs, "VENDOR", tmp_path / "vendor/refs")
    (tmp_path / "problems/p").mkdir(parents=True)
    for repo, f in (("a/seed", "k.cu"), ("t/spec", "def.py")):
        d = refs.local_dir(repo)
        d.mkdir(parents=True)
        (d / f).write_text("x")
    refs.save("p", [{"repo": "a/seed", "role": "seed", "paths": ["k.cu"], "status": "ok", "license": "MIT", "why": "w"},
                    {"repo": "t/spec", "role": "spec", "paths": ["def.py"], "status": "ok", "license": "NONE"}])
    assert [r["repo"] for r in refs.load("p")] == ["a/seed", "t/spec"]
    cfg = driver.ProblemCfg("p", "c", "cuda", "problems/p/solution/solution.cu", 100)
    inputs = []
    text = driver.reference_block(cfg, inputs, milestone=False)
    assert "a/seed" in text and Path("vendor/refs/a__seed/k.cu") in inputs
    inputs = []
    driver.reference_block(cfg, inputs, milestone=True)
    assert inputs == [Path("vendor/refs/t__spec/def.py")]  # 有里程碑时 seed/oracle 源码只给 teacher
