"""Local CUDA FP32 screening for the published practice shapes."""
import torch

CASES = [(1024, 1024), (1024, 4096), (2048, 8192), (512, 16384)]
CHECK_CASES = [(3, 37)]
RTOL, ATOL = (2e-4, 1e-4)


def case_name(case):
    return f"shape={case}"


def make_args(case, generator):
    inputs = torch.randn(case, device="cuda", dtype=torch.float32, generator=generator)
    return [inputs, torch.empty_like(inputs), *case], [1]


def reference(args, case):
    inputs = args[0]
    return [inputs / (inputs.square().mean(dim=1, keepdim=True) + 1e-5).sqrt()]


def verify(actual, expected):
    if not torch.allclose(actual, expected, rtol=RTOL, atol=ATOL):
        return False, f"maximum absolute error {(actual - expected).abs().max().item():.3g}"
    return True, ""
