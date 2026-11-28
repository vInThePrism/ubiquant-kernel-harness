"""平台等价的静态检查（来源：Tensara engine/utils.py 的禁用扫描 + 2026-11-21 平台实测新增规则）。

宁可误报：平台的部分检查不去注释（Python 系提交里出现 `torch.` / `import torch` / `exec(` 即拒）。
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, asdict

MAX_CODE_UNITS = 524_288  # 平台上限按 JS 字符串单元（UTF-16 code unit）计

# 实测：平台对 CUDA 的 #include 有白名单（报错 "CUDA includes must use an allowed bundled or standard header"）。
# 白名单原文未公开；下面是"大概率允许"的集合，未列出的给 warning，需用一次 Run 验证后补进来。
CUDA_INCLUDE_ALLOW = {
    "cuda_runtime.h", "cuda_runtime_api.h", "cuda.h", "cuda_fp16.h", "cuda_bf16.h", "cuda_fp8.h",
    "mma.h", "cuda_pipeline.h", "cuda_awbarrier.h", "cooperative_groups.h", "device_launch_parameters.h",
    "vector_types.h", "math_constants.h", "stdint.h", "stdio.h", "stdlib.h", "math.h", "float.h", "limits.h",
    "assert.h", "string.h", "cstdint", "cstdio", "cstdlib", "cmath", "cfloat", "climits", "cassert", "cstring",
    "algorithm", "utility", "type_traits", "array", "limits", "tuple", "initializer_list", "cstddef",
}
CUDA_INCLUDE_ALLOW_PREFIX = ("cooperative_groups/", "cuda/")
# 实测确认被拒：cutlass/、cute/（2026-11-21，__has_include 探针触发 Compile Error）
CUDA_INCLUDE_DENY_PREFIX = ("cutlass/", "cute/", "thrust/", "cub/")

CUDA_FORBIDDEN = [
    (r"#\s*include\s*<thrust/", "thrust"),
    (r"\bthrust::", "thrust"),
    (r"\bstd::sort\b", "std::sort"),
    (r"\bstd::stable_sort\b", "std::stable_sort"),
    (r"\bqsort\s*\(", "qsort"),
]
PY_RAW_FORBIDDEN = [  # 不去注释，原样匹配（Tensara _run_frontend_style_validation）
    (r"torch\.", "PyTorch reference (even in comments)"),
    (r"import torch", "PyTorch import (even in comments)"),
    (r"exec\s*\(\s*[^)]*\)", "exec()"),
]
PY_DANGEROUS_CALLS = {"sorted", "eval", "exec", "open", "__import__", "compile", "getattr", "setattr", "globals", "locals", "vars"}
PY_FORBIDDEN_MODULES = {"subprocess", "tailscale", "importlib", "cupy", "thrust", "os", "sys", "inspect", "ctypes", "socket"}


@dataclass
class Violation:
    rule: str
    line: int
    text: str
    severity: str = "error"  # error = 平台会拒；warning = 可能被拒，需 Run 验证


def _strip_c(s: str) -> str:
    s = re.sub(r'"(?:\\.|[^"\\\n])*"', '""', s)
    s = re.sub(r"'(?:\\.|[^'\\\n])*'", "''", s)
    s = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)


def _line_of(src: str, pos: int) -> int:
    return src.count("\n", 0, pos) + 1


def code_units(src: str) -> int:
    return len(src.encode("utf-16-le")) // 2


def lint_cuda(src: str) -> list[Violation]:
    out: list[Violation] = []
    clean = _strip_c(src)
    for pat, name in CUDA_FORBIDDEN:
        for m in re.finditer(pat, clean):
            out.append(Violation(f"forbidden:{name}", _line_of(clean, m.start()), m.group(0)))
    for m in re.finditer(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', src, flags=re.M):
        hdr, ln = m.group(1), _line_of(src, m.start())
        if hdr.startswith(CUDA_INCLUDE_DENY_PREFIX):
            out.append(Violation("include:denied", ln, hdr))
        elif hdr not in CUDA_INCLUDE_ALLOW and not hdr.startswith(CUDA_INCLUDE_ALLOW_PREFIX):
            out.append(Violation("include:unverified", ln, hdr, "warning"))
    if not re.search(r'extern\s+"C"\s+void\s+solution\s*\(', src):
        out.append(Violation("entry:missing", 1, 'extern "C" void solution(...)'))
    # ForgeKernel 竞赛 harness 的静态检查拒绝计时/探测/进程调用：评测入口里出现它们多半是在测评测器本身
    for m in re.finditer(r"\b(?:cupti\w*|nvml\w*|cudaEventElapsedTime|system|popen)\s*\(", clean):
        out.append(Violation("anti-gaming:measurement-or-process-call", _line_of(clean, m.start()), m.group(0),
                             "warning"))
    if re.search(r"\bcudaStreamCreate", clean):
        out.append(Violation("style:custom-stream", _line_of(clean, clean.index("cudaStreamCreate")),
                             "custom CUDA stream (FAQ: not recommended)", "warning"))
    return out


def lint_python(src: str) -> list[Violation]:
    out: list[Violation] = []
    for pat, name in PY_RAW_FORBIDDEN:
        for m in re.finditer(pat, src):
            out.append(Violation(f"forbidden:{name}", _line_of(src, m.start()), m.group(0)))
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return out + [Violation("syntax", e.lineno or 1, str(e))]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in PY_FORBIDDEN_MODULES:
                    out.append(Violation("forbidden:import", node.lineno, a.name))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.split(".")[0] in PY_FORBIDDEN_MODULES:
                out.append(Violation("forbidden:import", node.lineno, mod))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in PY_DANGEROUS_CALLS:
            out.append(Violation("forbidden:builtin", node.lineno, node.func.id))
        elif isinstance(node, ast.Attribute):
            # 实测：平台拒绝 dunder 内省（"Python introspection is not supported: __version__"）
            if node.attr.startswith("__") and node.attr.endswith("__"):
                out.append(Violation("forbidden:introspection", node.lineno, node.attr))
            if node.attr in ("sort", "sorted", "topk", "top_k"):
                out.append(Violation("forbidden:sort/topk", node.lineno, node.attr))
    if not any(isinstance(n, ast.FunctionDef) and n.name == "solution" for n in tree.body):
        out.append(Violation("entry:missing", 1, "def solution(...)"))
    return out


def lint(src: str, lang: str) -> dict:
    lang = lang.lower()
    if lang in ("cuda", "cpp", "c++"):
        vs = lint_cuda(src)
    elif lang in ("triton", "cute", "python"):
        vs = lint_python(src)
    else:
        raise ValueError(f"unknown lang {lang}")
    n = code_units(src)
    if n > MAX_CODE_UNITS:
        vs.append(Violation("size", 1, f"{n} code units > {MAX_CODE_UNITS}"))
    errors = [v for v in vs if v.severity == "error"]
    return {"ok": not errors, "code_units": n, "violations": [asdict(v) for v in vs]}
