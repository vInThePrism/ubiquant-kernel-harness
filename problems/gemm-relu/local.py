"""gemm-relu 本地规格：与 tensara/problems 的 gemm-relu/def.py 一致（输入 U[-1,1]，allclose + 零个数完全相等）。"""
import torch

CASES = [dict(B=512, N=6144, M=1024), dict(B=512, N=8192, M=1024), dict(B=512, N=8192, M=2048),
         dict(B=1024, N=2048, M=2048), dict(B=1024, N=4096, M=2048), dict(B=1024, N=4096, M=4096)]
CHECK_CASES = [dict(B=4, N=4, M=4), dict(B=33, N=100, M=65), dict(B=128, N=257, M=192)]


def case_name(c):
    return f"B={c['B']},N={c['N']},M={c['M']}"


def make_args(c, g):
    B, N, M = c["B"], c["N"], c["M"]
    r = lambda *s: torch.rand(s, device="cuda", dtype=torch.float32, generator=g) * 2 - 1
    A, W, b = r(B, N), r(M, N), r(M)
    C = torch.empty(B, M, device="cuda", dtype=torch.float32)
    return [A, W, b, C, B, N, M], [3]


def reference(args, c):
    A, W, b = args[0], args[1], args[2]
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return [torch.relu(A @ W.T + b)]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def verify(actual, expected):
    if torch.isnan(actual).any():
        return False, "NaN left in output"
    if not torch.allclose(actual, expected, rtol=3e-3, atol=2e-4):
        return False, f"max diff {(actual - expected).abs().max().item():.3g}"
    ez, az = int((expected == 0).sum()), int((actual == 0).sum())
    if ez != az:
        return False, f"Expected {ez} zeros, got {az} zeros"
    return True, ""
