from harness.lint.rules import lint

OK_CUDA = '#include <cuda_runtime.h>\nextern "C" void solution(const float* a, float* b, size_t n) {}\n'


def test_cuda_ok():
    assert lint(OK_CUDA, "cuda")["ok"]


def test_cuda_forbidden_and_comment_ignored():
    assert not lint(OK_CUDA + "void f(){ std::sort(0,0); }", "cuda")["ok"]
    assert lint(OK_CUDA + "// std::sort is banned\n", "cuda")["ok"]


def test_cuda_include_denied():
    r = lint("#include <cutlass/cutlass.h>\n" + OK_CUDA, "cuda")
    assert not r["ok"] and r["violations"][0]["rule"] == "include:denied"


def test_cuda_include_unverified_is_warning():
    r = lint("#include <cuda/barrier>\n#include <foo.h>\n" + OK_CUDA, "cuda")
    assert r["ok"] and [v["rule"] for v in r["violations"]] == ["include:unverified"]


PY_OK = "import triton\nimport triton.language as tl\n\ndef solution(A, B):\n    pass\n"


def test_python_ok():
    assert lint(PY_OK, "triton")["ok"]


def test_python_torch_in_comment_rejected():
    assert not lint(PY_OK + "# uses torch.mm as reference\n", "triton")["ok"]


def test_python_dunder_rejected():
    assert not lint(PY_OK + "print(triton.__version__)\n", "triton")["ok"]


def test_python_sort_alias():
    assert not lint("import triton.language as L\n" + PY_OK + "x = tl.sort\n", "triton")["ok"]
