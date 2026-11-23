"""Optional diagnostic measurement policies for dedicated NVIDIA workers."""
import os
import subprocess


def clock_sample(uuid):
    output = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=clocks.current.sm",
                                     "--format=csv,noheader,nounits"], text=True, timeout=10)
    return int(output.strip())


def cache_buffer(torch, policy):
    if policy not in ("platform", "cold", "warm"):
        raise ValueError("HARNESS_CACHE must be platform, cold or warm")
    if policy != "cold":
        return None
    size = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "L2_cache_size", 0)
    if not size:
        raise RuntimeError("device L2 size unavailable")
    return torch.empty(4 * size, device="cuda", dtype=torch.uint8)
