import sys
from pathlib import Path
from types import ModuleType

import pytest

from harness.local.cute_backend import load_cute

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "problems/gemm-relu/solution/solution.py"


def test_prepare_reuses_code_binds_new_buffers(monkeypatch, tmp_path):
    modules = {}
    for name in ("torch", "cutlass", "cutlass.cute", "cutlass.cute.runtime"):
        modules[name] = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
    modules["cutlass"].cute = modules["cutlass.cute"]
    calls = []

    class Tensor:
        device, dtype = "cuda", "fp32"

        def __init__(self, pointer, shape=(4,)):
            self.pointer, self.shape = pointer, shape

        def data_ptr(self):
            return self.pointer

        def stride(self):
            return (1,)

    def compile_kernel(entry, *args, **kwargs):
        calls.append((args, kwargs))
        return object()

    modules["torch"].Tensor = Tensor
    modules["cutlass.cute"].compile = compile_kernel
    modules["cutlass.cute.runtime"].from_dlpack = lambda arg, assumed_align: (arg.pointer, assumed_align)
    src = tmp_path / "kernel.py"
    src.write_text("def solution(x, size): pass")
    prepare = load_cute(src, "sm_90a")
    first, _ = prepare([Tensor(32), 4])
    second, args = prepare([Tensor(64), 4])
    assert second is first and args == [(64, 16), 4]
    assert prepare([Tensor(68), 4])[1][0] == (68, 16)   # 与平台一致：始终 assumed_align=16
    prepare([Tensor(64, (8,)), 8])
    assert len(calls) == 2 and calls[0][1] == {}          # 与平台一致：cute.compile 不带选项


def test_gemm_seed_on_hopper():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper GPU")
    pytest.importorskip("cutlass.cute")
    prepare = load_cute(SEED, "sm_90a")
    from harness.local.run import load_spec
    spec = load_spec("gemm-relu")
    for case in spec.CHECK_CASES:
        gen = torch.Generator(device="cuda").manual_seed(42)
        args, out = spec.make_args(case, gen)
        expected, = spec.reference(args, case)
        fn, params = prepare(args)
        fn(*params)
        torch.cuda.synchronize()
        ok, reason = spec.verify(args[out[0]], expected)
        assert ok, reason
