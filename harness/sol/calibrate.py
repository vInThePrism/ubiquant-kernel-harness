"""Measure sustained FP32 GEMM and device-copy rates for the local stopping policy."""
import argparse
import json
import statistics
from pathlib import Path


def bound(rows, definition, calibration):
    from .problems import match_case
    total = 0.
    seen = set()
    for row in rows:
        case = match_case(definition, row["name"])
        if case is None or case.name in seen:
            return None
        seen.add(case.name)
        total += max(case.flops / calibration["flops_per_us"], case.min_bytes / calibration["bytes_per_us"])
    return total if len(seen) == len(definition.cases) else None


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    a, b, c = [torch.randn(4096, 4096, device="cuda", dtype=torch.float32) for _ in range(3)]
    def elapsed(fn):
        for _ in range(5):
            fn()
        times = []
        for _ in range(20):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            fn()
            end.record()
            end.synchronize()
            times.append(1000 * start.elapsed_time(end))
        return statistics.median(times)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    args.out.write_text(json.dumps(dict(uuid=str(props.uuid), dtype="fp32", flops_per_us=2*4096**3 /
        elapsed(lambda: torch.mm(a, b, out=c)), bytes_per_us=2*a.numel()*4 / elapsed(lambda: c.copy_(a)))))
if __name__ == "__main__":
    main()
