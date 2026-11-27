"""Local CUDA FP32 screening for the published practice shapes."""
import torch

CASES = [(4096, 4096), (6144, 4096), (4096, 7168), (4096, 8192), (8192, 8192)]
CHECK_CASES = [(3, 37)]
RTOL, ATOL = (1e-4, 1e-5)


def case_name(case):
    return f"{case[0]}x{case[1]}"


def make_args(case, generator):
    inputs = torch.randn(case, device="cuda", dtype=torch.float32, generator=generator)
    return [inputs, torch.empty_like(inputs), *case], [1]


def reference(args, case):
    inputs = args[0]
    return [torch.nn.functional.selu(inputs)]


def verify(actual, expected):
    if not torch.allclose(actual, expected, rtol=RTOL, atol=ATOL):
        return False, f"maximum absolute error {(actual - expected).abs().max().item():.3g}"
    return True, ""
