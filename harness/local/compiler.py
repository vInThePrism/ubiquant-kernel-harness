"""Build once and keep compiler evidence alongside the exact loadable CUDA binary."""
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


class BuildError(RuntimeError):
    def __init__(self, feedback):
        self.feedback = feedback
        super().__init__(feedback["log"][-3000:])


def diagnostics(log):
    rows = []
    for line in log.splitlines():
        match = re.match(r"(.+?)(?:\((\d+)\)|:(\d+)(?::\d+)?):?\s*(?:fatal )?(error|warning)\b[^:]*:\s*(.*)", line, re.I)
        if match:
            file, line1, line2, severity, message = match.groups()
            rows.append(dict(file=file, line=int(line1 or line2), severity=severity.lower(), message=message[:600]))
    return rows[:30]


def ptxas_resources(log):
    functions = {}
    current = None
    for line in log.splitlines():
        m = re.search(r"(?:Compiling entry function '([^']+)'|Function properties for\s+(\S+))", line)
        if m:
            current = functions.setdefault(m[1] or m[2], {})
        if current is None:
            continue
        for field, pattern in (("registers", r"Used (\d+) registers"), ("static_smem_bytes", r"(\d+) bytes smem"),
                               ("stack_bytes", r"(\d+) bytes stack frame"), ("spill_store_bytes", r"(\d+) bytes spill stores"),
                               ("spill_load_bytes", r"(\d+) bytes spill loads")):
            m = re.search(pattern, line)
            if m:
                current[field] = int(m[1])
    return functions


def sass_instructions(dump):
    """Static instruction sites per function. Never interpret site counts as executed instructions."""
    sites = {}
    current = None
    for line in dump.splitlines():
        m = re.search(r"^\s*Function\s*:\s*(\S+)", line)
        if m:
            current = sites.setdefault(m[1], {})
        ins = re.match(r"\s*/\*[0-9a-fA-F]+\*/\s*(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)((?:\.[A-Z0-9_]+)*)", line)
        if ins and current is not None:
            op = ins[1]
            current[op] = current.get(op, 0) + 1
            if op in MEMORY_OPS:
                # 保留宽度后缀（LDG.E.128 = 128 位向量化读；LDL/STL = 寄存器溢出到 local memory）
                width = next((w for w in ins[2].split(".") if w in ("64", "128", "U8", "S8", "U16", "S16")), "32")
                key = f"{op}.{width}"
                current[key] = current.get(key, 0) + 1
    return sites


MEMORY_OPS = ("LDG", "STG", "LDS", "STS", "LDL", "STL", "LDGSTS", "RED", "ATOMG")


def build_cuda(src, arch, cache):
    code = src.read_bytes()
    version = subprocess.check_output(["nvcc", "--version"], text=True, timeout=15).strip()
    flags = ["-std=c++20", "-O3", f"-arch={arch}", "-Xcompiler", "-fPIC", "-shared", "-lineinfo", "-Xptxas=-v"]
    from .emu_h20 import nvcc_flags   # 模拟 H20 时：-include h20_emu.h，让 SM 数查询返回 78（不开模拟时为空）
    flags += nvcc_flags()
    key = hashlib.sha256(code + version.encode() + repr(flags).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    entry = cache / key
    if not entry.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp) / "entry"
            stage.mkdir()
            binary = stage / "kernel.so"
            proc = subprocess.run(["nvcc", *flags, "-o", str(binary), str(src.resolve())],
                                  capture_output=True, text=True, timeout=300)
            log = proc.stdout + proc.stderr
            info = dict(status="error" if proc.returncode else "compiled", tool="nvcc", version=version, arch=arch,
                        source_sha=hashlib.sha256(code).hexdigest(), flags=flags, diagnostics=diagnostics(log),
                        log=log[-12000:], functions=ptxas_resources(log))
            if proc.returncode:
                raise BuildError(info)
            info["binary_sha"] = hashlib.sha256(binary.read_bytes()).hexdigest()
            try:
                dump = subprocess.run(["cuobjdump", "--dump-sass", str(binary)], capture_output=True, text=True, timeout=45)
                sites = sass_instructions(dump.stdout)
                info["sass"] = ({"status": "collected", "static_sites": sites} if not dump.returncode and sites else
                                {"status": "unavailable", "detail": (dump.stderr or "no functions decoded")[-500:]})
            except (OSError, subprocess.TimeoutExpired) as exc:
                info["sass"] = {"status": "unavailable", "detail": str(exc)}
            try:
                ptx = subprocess.run(["cuobjdump", "--dump-ptx", str(binary)], capture_output=True, text=True, timeout=45)
                # A machine-code-only image is common. Never recompile a different
                # artifact and attribute its virtual ISA to this binary.
                entries = re.findall(r"\.entry\s+([^\s(]+)", ptx.stdout)
                info["ptx"] = {"status": "embedded" if entries else "not_observed", "entries": entries,
                               "mechanisms": sorted(set(re.findall(
                                   r"(?m)^\s*(?:@!?%\w+\s+)?(wgmma\.mma_async[.\w]*|cp\.async\.bulk\.tensor[.\w]*|mbarrier[.\w]*)\b",
                                   ptx.stdout)))}
                if ptx.returncode:
                    info["ptx"] = {"status": "unavailable", "detail": ptx.stderr[-500:]}
            except (OSError, subprocess.TimeoutExpired) as exc:
                info["ptx"] = {"status": "unavailable", "detail": str(exc)}
            (stage / "compiler.json").write_text(json.dumps(info))
            try:
                os.rename(stage, entry)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not entry.is_dir():
                    raise
    return entry / "kernel.so", json.loads((entry / "compiler.json").read_text())
