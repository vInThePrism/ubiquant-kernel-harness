"""CuTe DSL host adapter. Cache executable code only; bind fresh buffers for every launch.

参数绑定与平台一致（tensara engine/utils.py: cast_to_cute + cute.compile(solution, *parameters)）：
张量用 from_dlpack(t, assumed_align=16)，标量原样传 Python 值，cute.compile 不带额外选项。
编译目标由 CuTe DSL 自己按本机 GPU 决定（需要覆盖时用 CuTe DSL 的环境变量，而不是改这里）。"""
from contextlib import contextmanager
import os
import subprocess
from .compiler import sass_instructions
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile

from harness.lint.rules import lint


@contextmanager
def chdir(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class CandidateError(RuntimeError):
    """The submitted module or one of its JIT specializations could not compile."""


def load_cute(src, arch, *, inspect_binary=False):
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
    feedback = {"tool": "cute.compile", "source_sha": hashlib.sha256(code).hexdigest(),
                "specializations": [], "sass": {"status": "unavailable"}}

    def prepare(args):
        params, signature = [], []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                params.append(from_dlpack(arg, assumed_align=16))
                signature.append((arg.device, arg.dtype, tuple(arg.shape), arg.stride()))
            else:
                params.append(arg)
                signature.append((type(arg), arg))
        key = tuple(signature)
        if key not in cache:
            try:
                record = {"signature": str(key), "status": "compiled"}
                if inspect_binary:
                    directory = Path(work.name) / str(len(cache))
                    directory.mkdir()
                    with chdir(directory):
                        cache[key] = cute.compile(entry, *params, options="--keep-cubin --keep-ptx")
                    record["binaries"] = []
                    for binary in directory.rglob("*.cubin"):
                        data = {"sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
                        try:
                            dump = subprocess.run(["cuobjdump", "--dump-sass", str(binary)], capture_output=True,
                                                  text=True, timeout=45, check=True)
                            data["static_sites"] = sass_instructions(dump.stdout)
                        except (OSError, subprocess.SubprocessError) as exc:
                            data["detail"] = str(exc)
                        record["binaries"].append(data)
                    if any(b.get("static_sites") for b in record["binaries"]):
                        feedback["sass"] = {"status": "collected", "scope": "per specialization"}
                else:
                    cache[key] = cute.compile(entry, *params)
                feedback["specializations"].append(record)
            except Exception as exc:
                feedback["specializations"].append({"signature": str(key), "status": "error", "message": str(exc)[-3000:]})
                raise CandidateError(str(exc)) from exc
        return cache[key], params

    prepare.compiler = feedback
    prepare.source_dir = work  # DSL compilation may inspect the file after import.
    return prepare
