"""Every active rule replays its concrete fixtures and the known-good corpus. A rule accepted via
`harness.evolve accept` joins this file automatically: its fixtures become regression tests."""
from pathlib import Path

import pytest

from harness import rules
from harness.evolve.corpus import known_good
from harness.rules import api

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = rules.active_rules()
CORPUS = known_good(ROOT)


def fixtures(kind):
    return [(m, f) for m in ACTIVE for f in sorted((rules.FIXTURES / m.RULE["id"] / kind).glob("*"))]


def test_every_active_rule_has_both_fixture_kinds():
    for m in ACTIVE:
        assert m.RULE["id"] == Path(m.__file__).stem
        for kind in ("bad", "good"):
            assert list((rules.FIXTURES / m.RULE["id"] / kind).glob("*")), (m.RULE["id"], kind)


@pytest.mark.parametrize("module,path", fixtures("bad"), ids=lambda x: getattr(x, "name", ""))
def test_rule_flags_bad_fixture(module, path):
    assert rules.run(path.read_text(), "cuda", rules=[module])


@pytest.mark.parametrize("module,path", fixtures("good"), ids=lambda x: getattr(x, "name", ""))
def test_rule_accepts_good_fixture(module, path):
    assert rules.run(path.read_text(), "cuda", rules=[module]) == []


@pytest.mark.parametrize("path", [p for p in CORPUS if p.suffix == ".cu"], ids=lambda p: p.name)
def test_known_good_corpus_has_no_findings(path):
    assert rules.run(path.read_text(), "cuda") == []


def test_page_free_finding_names_the_missing_order():
    bad = rules.FIXTURES / "elected-publish-without-warp-sync/bad/page_free_early.cu"
    (f,) = rules.run(bad.read_text(), "cuda")
    assert f["line"] == 11 and "atomicAdd" in f["message"] and "__syncwarp" in f["message"]


def test_api_blocks_and_iteration_scope():
    code = api.strip_comments('void f(){ for(;;){ a(); /* if (x) */ if (lane == 0) { atomicAdd(p,1); } else { b(); } } }\n'
                              'const char* s = "// not a comment";')
    assert "// not a comment" in code and "if (x)" not in code
    (blk,) = list(api.if_blocks(code, r"lane\s*==\s*0"))
    assert "atomicAdd" in blk.body(code) and blk.else_blocks and "b()" in blk.else_blocks[0].body(code)
    assert api.preceding_in_iteration(code, blk.start).lstrip("{ ").startswith("a();")


NVCC = __import__("shutil").which("nvcc")


@pytest.mark.skipif(not NVCC, reason="nvcc not on PATH")
@pytest.mark.parametrize("module,path", [x for x in fixtures("good") if x[1].suffix == ".cu"], ids=lambda x: getattr(x, "name", ""))
def test_good_fixtures_are_real_kernels(module, path, tmp_path):
    """Fixtures are concrete code, not sketches: every good one must build like a submission."""
    import subprocess
    p = subprocess.run([NVCC, "-arch=sm_90a", "-c", str(path), "-o", str(tmp_path / "f.o")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-800:]
