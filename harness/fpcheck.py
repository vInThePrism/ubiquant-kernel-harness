"""SMT counterexample search for a scalar binary32 expression over all input bit patterns."""
import argparse
import ast
import ctypes
import ctypes.util
import json
from pathlib import Path
import re


def translate(text):
    def node(n):
        if isinstance(n, ast.Name) and n.id in ("acc", "bias"):
            return n.id, n.id
        if isinstance(n, ast.Constant) and type(n.value) is int and n.value == 0:
            return "(_ +zero 8 24)", "0.f"
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Mult)):
            a, ac = node(n.left)
            b, bc = node(n.right)
            op, intrinsic = ("add", "__fadd_rn") if isinstance(n.op, ast.Add) else ("mul", "__fmul_rn")
            return f"(fp.{op} RNE {a} {b})", f"{intrinsic}({ac}, {bc})"
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "relu" and len(n.args) == 1 and not n.keywords:
            a, ac = node(n.args[0])
            return f"(ite (fp.gt {a} (_ +zero 8 24)) {a} (_ +zero 8 24))", f"(({ac}) > 0.f ? ({ac}) : 0.f)"
        raise ValueError("unsupported FP IR expression")
    if len(text) > 256:
        raise ValueError("FP expression too large")
    return node(ast.parse(text, mode="eval").body)


def prove(candidate, reference):
    a, _ = translate(candidate)
    b, _ = translate(reference)
    lib = ctypes.CDLL(ctypes.util.find_library("z3") or "libz3.so")
    ptr = ctypes.c_void_p
    for name, args, result in (("Z3_mk_config", [], ptr), ("Z3_mk_context", [ptr], ptr),
            ("Z3_del_context", [ptr], None), ("Z3_del_config", [ptr], None),
            ("Z3_eval_smtlib2_string", [ptr, ctypes.c_char_p], ctypes.c_char_p)):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    cfg = lib.Z3_mk_config()
    ctx = lib.Z3_mk_context(cfg)
    try:
        script = f"""(set-option :timeout 5000)
(set-logic QF_FP)
(declare-const acc (_ FloatingPoint 8 24))
(declare-const bias (_ FloatingPoint 8 24))
(assert (not (= {a} {b})))
(check-sat)"""
        answer = lib.Z3_eval_smtlib2_string(ctx, script.encode()).decode().strip()
        return {"unsat": "equivalent", "sat": "counterexample"}.get(answer, "unknown")
    finally:
        lib.Z3_del_context(ctx)
        lib.Z3_del_config(cfg)


def check(source, reference):
    match = re.search(r"(?m)^// @fp32 (.+)$", source)
    if not match:
        raise ValueError("missing FP expression")
    expr = match[1]
    status = prove(expr, reference)
    if status != "equivalent":
        raise ValueError(f"FP32 verifier: {status}")
    _, code = translate(expr)
    source, count = re.subn(r"(?m)^(\s*)return [^;\n]*; // @fp32-result$", lambda m: m[1]+"return "+code+"; // @fp32-result", source)
    if count != 1:
        raise ValueError("expected one FP32 result site")
    return source


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate")
    p.add_argument("reference")
    a = p.parse_args()
    status = prove(a.candidate, a.reference)
    print(json.dumps({"status": status}))
    raise SystemExit(0 if status == "equivalent" else 1)
