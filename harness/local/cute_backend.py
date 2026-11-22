"""CuTe DSL host adapter. Cache executable code only; bind fresh buffers for every launch."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile

from harness.lint.rules import lint


class CandidateError(RuntimeError):
    """The submitted module or one of its JIT specializations could not compile."""


def load_cute(src, arch):
    import torch
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    code = src.read_bytes()
    validation = lint(code.decode(), "cute")
    if not validation["ok"]:
        raise CandidateError(str(validation["violations"])[:1500])
    # Use a new source path so Python bytecode and DSL source discovery see this exact revision.
    work = tempfile.TemporaryDirectory(prefix="kernel-cute-")
    name = "candidate_" + hashlib.sha256(code).hexdigest()
    path = Path(work.name) / (name + ".py")
    path.write_bytes(code)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        entry = module.solution
    except Exception as exc:
        raise CandidateError(str(exc)) from exc

    cache = {}

    def prepare(args):
        params, signature = [], []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                address = arg.data_ptr()
                alignment = min(16, address & -address) if address else 1
                params.append(from_dlpack(arg, assumed_align=alignment))
                signature.append((arg.device, arg.dtype, tuple(arg.shape), arg.stride(), alignment))
            else:
                params.append(arg)
                signature.append((type(arg), arg))
        key = tuple(signature)
        if key not in cache:
            try:
                cache[key] = cute.compile(entry, *params, options=f"--gpu-arch={arch}")
            except Exception as exc:
                raise CandidateError(str(exc)) from exc
        return cache[key], params

    prepare.source_dir = work  # DSL compilation may inspect the file after import.
    return prepare
