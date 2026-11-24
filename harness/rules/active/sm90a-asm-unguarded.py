"""wgmma / setmaxnreg exist only in the sm_90a feature set. nvcc 13 with `-arch=sm_90a` builds an
sm_90a cubin AND a compute_90 PTX image; ptxas rejects these instructions in the latter, so the
whole translation unit fails to compile unless the asm sits under __CUDA_ARCH_FEAT_SM90_ALL."""
import re

RULE = {"id": "sm90a-asm-unguarded", "lang": "cuda", "severity": "error",
        "summary": "wgmma/setmaxnreg asm outside #if defined(__CUDA_ARCH_FEAT_SM90_ALL)",
        "origin": "compile escape 2026-11-24: nvcc 13.0.88 -arch=sm_90a, ptxas on compute_90 PTX "
                  "(fixtures/sm90a-asm-unguarded/bad/wgmma_unguarded_nvcc13.cu)"}

ARCH_SPECIFIC = re.compile(r'"[^"\n]*\b(wgmma\.[\w.]+|setmaxnreg[\w.]*)[^"\n]*"')
FEATURE = "__CUDA_ARCH_FEAT_SM90_ALL"


def guarded_lines(code):
    """Per line: True when every path to it has the sm_90a feature macro defined."""
    stack, out = [], []
    for line in code.split("\n"):
        d = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", line)
        if d:
            kind, cond = d.group(1), d.group(2)
            positive = FEATURE in cond and not re.search(r"!\s*defined\s*\(?\s*" + FEATURE, cond) and kind != "ifndef"
            negative = FEATURE in cond and not positive
            if kind in ("if", "ifdef", "ifndef"):
                stack.append(dict(guard=positive, negated=negative))
            elif kind == "elif" and stack:
                stack[-1].update(guard=positive, negated=False)
            elif kind == "else" and stack:
                stack[-1]["guard"], stack[-1]["negated"] = stack[-1]["negated"], False
            elif kind == "endif" and stack:
                stack.pop()
        out.append(any(f["guard"] for f in stack))
    return out


def check(ctx):
    code = ctx.code
    guarded = guarded_lines(code)
    out = []
    for m in ARCH_SPECIFIC.finditer(code):
        line = code.count("\n", 0, m.start())
        if not guarded[line]:
            out.append((m.start(), f"'{m.group(1)}' is sm_90a-only but not under #if defined({FEATURE}); "
                                   "nvcc -arch=sm_90a also assembles compute_90 PTX and ptxas rejects it there. "
                                   "Wrap the asm (or the helper that emits it) in that #if."))
    return out
