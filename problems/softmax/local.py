"""Local Softmax adapter for practice-2026-11-26."""
import torch

CASES = [
    ((16, 128, 256), 1, "normal"),
    ((32, 512, 512), 2, "uniform"),
    ((8, 1024, 1024), 1, "normal"),
    ((64, 128, 128, 128), 2, "uniform"),
    ((4, 256, 256, 256), 3, "normal"),
    ((128, 10), 1, "normal"),
    ((256, 50, 50), 0, "uniform"),
]


def case_name(case):
    shape, dim, distribution = case
    return f"shape={shape}, dim={dim}, dist={distribution}"


def make_args(case, generator):
    shape, dim, distribution = case
    sample = torch.rand if distribution == "uniform" else torch.randn
    input_tensor = sample(shape, device="cuda", dtype=torch.float32, generator=generator)
    output = torch.empty_like(input_tensor)
    device_shape = torch.tensor(shape, device="cuda", dtype=torch.int64)
    return [input_tensor, dim, output, device_shape, len(shape)], [2]


def reference(args, case):
    return [torch.softmax(args[0], dim=case[1])]


def verify(actual, expected):
    if not torch.allclose(actual, expected, rtol=1e-4, atol=1e-6):
        return False, f"maximum absolute error {(actual - expected).abs().max().item():.3g}"
    return True, ""
