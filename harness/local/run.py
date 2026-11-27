"""本地评测（A 轨，GPU 机上运行；纯脚本，零 token）。

每题提供 problems/<slug>/local.py：
  CASES: list[dict]                       性能用例（与平台一致）
  CHECK_CASES: list[dict]（可选）         额外正确性用例（边界、非 2 的幂）
  make_args(case, gen) -> (args, out_idx) 按 solution 签名顺序的参数（torch 张量 / int），out_idx 为输出位置
  reference(args, case) -> list[Tensor]   期望输出（与 out_idx 一一对应）
  verify(actual, expected) -> (ok, msg)   与平台 verify_result 一致的检查
  case_name(case) -> str
本文件只是 harness，torch 在这里可以用（提交的解不含 torch）。
"""
from __future__ import annotations

import ctypes
import importlib.util
import importlib.metadata
import json
import os
import secrets
import statistics
import subprocess
import sys
from pathlib import Path

from .sanitizer import probe
from .protocol import cache_buffer, clock_sample
from .compiler import build_cuda, BuildError
from .cute_backend import CandidateError, load_cute

import torch

REPO = Path(__file__).resolve().parents[2]
BUILD = REPO / "build"


def load_spec(slug: str):
    p = REPO / "problems" / slug / "local.py"
    spec = importlib.util.spec_from_file_location(f"local_{slug}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compile_cuda(src: Path, arch: str = "sm_90a") -> Path:
    return build_cuda(src, arch, BUILD)[0]


def bind(so: Path):
    fn = ctypes.CDLL(str(so)).solution
    fn.restype = None
    return fn


def _ct(a):
    if isinstance(a, torch.Tensor):
        return ctypes.c_void_p(a.data_ptr())
    if isinstance(a, float):
        return ctypes.c_float(a)
    return ctypes.c_size_t(int(a))


def cuda_backend(src, arch):
    binary, feedback = build_cuda(src, arch, BUILD)
    fn = bind(binary)

    def prepare(args):
        return fn, [_ct(a) for a in args]

    prepare.compiler = feedback
    return prepare


def check(prepare, spec, seeds=None, holdout=None, case_index=None) -> dict:
    if seeds is None:
        seeds = [secrets.randbits(32) for _ in range(2)]
    if not spec.CASES:
        raise ValueError("empty performance case list")
    cases = ([spec.CASES[case_index]] if case_index is not None else
             list(getattr(spec, "CHECK_CASES", [])) + list(spec.CASES))
    results = []
    workload = [(case, s, False) for case in cases for s in seeds]
    if holdout:
        workload.extend((case, s, True) for s in seeds for case in holdout.cases(s))
    for case, s, hidden in workload:
        g = torch.Generator(device="cuda").manual_seed(s)
        args, out_idx = spec.make_args(case, g)
        if hidden:
            holdout.transform(args, case)
        ins = [a.clone() if isinstance(a, torch.Tensor) and i not in out_idx else None for i, a in enumerate(args)]
        for i in out_idx:
            args[i].fill_(float("nan") if args[i].is_floating_point() else 0)
        # Freeze the oracle before any candidate-controlled preparation or launch.
        exp = [value.clone() for value in spec.reference(args, case)]
        if not out_idx or len(out_idx) != len(exp):
            raise ValueError("output/reference arity mismatch")
        fn, params = prepare(args)
        ok, msg = True, ""
        for call in range(2):
            if call:
                # Reuse allocations with fresh values to exercise cached execution plans.
                fresh, fresh_out = spec.make_args(case, g)
                if hidden:
                    holdout.transform(fresh, case)
                if fresh_out != out_idx:
                    raise ValueError("unstable output signature")
                for i, original in enumerate(ins):
                    if original is not None:
                        args[i].copy_(fresh[i])
                        original.copy_(fresh[i])
                for i in out_idx:
                    args[i].fill_(float("nan") if args[i].is_floating_point() else 1)
                exp = [value.clone() for value in spec.reference(args, case)]
            fn(*params)
            torch.cuda.synchronize()
            for i, expected in zip(out_idx, exp):
                passed, detail = spec.verify(args[i], expected)
                if not passed:
                    ok, msg = False, f"call {call + 1}, output {i}: {detail}"
                    break
            for i, original in enumerate(ins):
                if original is not None and not torch.equal(original, args[i]):
                    ok, msg = False, f"call {call + 1}, input {i} modified"
                    break
            if not ok:
                break
        results.append({"case": spec.case_name(case), "seed": s, "holdout": case if hidden else None, "ok": ok, "msg": msg})
    return {"ok": all(r["ok"] for r in results), "cases": results}


def timing_policy():
    """kernel：只计 solution（默认，与平台逐用例时间吻合）；zero：清零也计入（FAQ 字面口径）。"""
    timing = os.getenv("HARNESS_TIMING", "kernel")
    if timing not in ("kernel", "zero"):
        raise ValueError("HARNESS_TIMING must be kernel or zero")
    cycles = int(os.getenv("HARNESS_LAUNCH_SLEEP_CYCLES", "200000"))  # H20 约 1.98 GHz，≈100 μs
    if cycles and not hasattr(torch.cuda, "_sleep"):
        cycles = 0
    return timing, max(0, cycles)


def traffic_bytes(args, out_idx) -> int:
    """理论最少 HBM 流量：每个输入张量读一次、每个输出写一次（不计 <4 KB 的元数据张量）。"""
    total = 0
    for i, a in enumerate(args):
        if isinstance(a, torch.Tensor) and a.is_cuda:
            size = a.numel() * a.element_size()
            if size >= 4096 or i in out_idx:
                total += size
    return total


def copy_floor_us(nbytes: int, sleep_cycles: int, iters: int = 30) -> float | None:
    """实测下限：同样流量（读 n/2 + 写 n/2）的显存到显存拷贝耗时。与 solution 用同一种计时方法。
    访存受限的 kernel 很难比它更快；大用例约为标称带宽的 90%，小用例里包含启动与延迟开销。"""
    half = nbytes // 2
    if half < 1024 or os.getenv("HARNESS_COPY_FLOOR", "1") == "0":
        return None
    src = torch.empty(half, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    dst.copy_(src)
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        if sleep_cycles:
            torch.cuda._sleep(sleep_cycles)
        st.record()
        dst.copy_(src)
        en.record()
        en.synchronize()
        times.append(st.elapsed_time(en) * 1000.0)
    del src, dst
    return statistics.median(times)


def input_bytes(args, out_idx) -> int:
    """只读一遍的输入流量（不含输出、不含 <4 KB 的元数据）：用来算“输入要读两遍”时的下限。"""
    return sum(a.numel() * a.element_size() for i, a in enumerate(args)
               if isinstance(a, torch.Tensor) and a.is_cuda and i not in out_idx and a.numel() * a.element_size() >= 4096)


def launch_facts(fn, params) -> list[dict]:
    """每个 kernel 的启动参数（grid、block、寄存器、共享内存、估计驻留），来自 CUPTI 活动追踪，不需要计数器权限。"""
    if os.getenv("HARNESS_LAUNCH_FACTS", "1") == "0":
        return []
    try:
        import json as _json
        import tempfile
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn(*params)
            torch.cuda.synchronize()
        with tempfile.NamedTemporaryFile("w+", suffix=".json") as tmp:
            prof.export_chrome_trace(tmp.name)
            events = _json.load(open(tmp.name)).get("traceEvents", [])
    except Exception:  # noqa: BLE001 —— 诊断失败不影响计时
        return []
    out = []
    for e in events:
        if e.get("cat") != "kernel":
            continue
        a = e.get("args") or {}
        block = a.get("block") or [0, 0, 0]
        threads = block[0] * block[1] * block[2] if len(block) == 3 else 0
        occ = a.get("est. achieved occupancy %")
        resident = int((occ / 100.0) * 64 // max(1, -(-threads // 32))) if occ and threads else None
        out.append({"name": e.get("name", "?")[:80], "us": e.get("dur"), "grid": a.get("grid"), "block": block,
                    "regs": a.get("registers per thread"), "smem": a.get("shared memory"), "resident": resident})
    return sorted(out, key=lambda k: -(k.get("us") or 0))[:3]


def arg_facts(args, out_idx) -> list[str]:
    """每个参数的形状与类型，给 agent 判断“几行、每行多长、每 SM 分到多少”。"""
    facts = []
    for i, a in enumerate(args):
        if isinstance(a, torch.Tensor):
            kind = "out" if i in out_idx else "in"
            facts.append(f"{kind}{tuple(a.shape)} {str(a.dtype).replace('torch.', '')}")
        elif isinstance(a, (int, float)):
            facts.append(repr(a))
    return facts


def bench(prepare, spec, iters: int = 100, warmup: int = 5, case_index=None) -> dict:
    """九坤 FAQ 口径：预热后同 shape 串行 iters 次，每次随机输入，取中位数，各用例求和。"""
    out = []
    cache = os.getenv("HARNESS_CACHE", "platform")
    eviction = cache_buffer(torch, cache)
    clock = int(os.getenv("HARNESS_VERIFY_SM_MHZ", "0"))
    uuid = os.getenv("CUDA_VISIBLE_DEVICES", "") if clock else ""
    if clock and not uuid.startswith("GPU-"):
        raise ValueError("clock verification requires a single visible GPU UUID")
    timing, sleep_cycles = timing_policy()
    from .emu_h20 import get as emulation
    emu = emulation()   # HARNESS_EMULATE_SMS=78：计时区内只让 kernel 用 78 个 SM（大卡模拟 H20）
    cases = spec.CASES if case_index is None else [spec.CASES[case_index]]
    for case in cases:
        g = torch.Generator(device="cuda").manual_seed(7)
        args, out_idx = spec.make_args(case, g)
        moved = traffic_bytes(args, out_idx)
        facts = arg_facts(args, out_idx)
        in_moved = input_bytes(args, out_idx)
        fn, params = prepare(args)
        baseline_allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        before_free = torch.cuda.mem_get_info()[0]
        for _ in range(warmup):
            fn(*params)
        torch.cuda.synchronize()
        observed_workspace = max(0, before_free - torch.cuda.mem_get_info()[0])
        warmup_peak = torch.cuda.max_memory_allocated()
        clocks = []
        ts = []
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            args, out_idx = spec.make_args(case, g)
            fn, params = prepare(args)
            torch.cuda.synchronize()
            if eviction is not None:
                eviction.fill_(1)
            elif cache == "warm":
                fn(*params)
            if timing == "kernel":
                # 平台逐用例时间与 H20 带宽上限对照，说明清零不在计时区内（2026-11-26 softmax 校准）。
                for i in out_idx:
                    args[i].zero_()
            if clock:
                torch.cuda.synchronize()
                clocks.append(clock_sample(uuid))
            if emu is not None:
                torch.cuda.synchronize()   # 清零等准备工作先跑完（用满 SM），再占住多余的 SM
                emu.arm()
            try:
                if sleep_cycles:
                    # GPU 先忙一段时间，CPU 在此期间把 record/fn 排进队列，计时区不再包含主机发射延迟。
                    torch.cuda._sleep(sleep_cycles)
                st.record()
                if timing != "kernel":
                    for i in out_idx:
                        args[i].zero_()
                fn(*params)
                en.record()
                en.synchronize()
            finally:
                if emu is not None:
                    emu.release()
            ts.append(st.elapsed_time(en) * 1000.0)
        if clock:
            clocks.append(clock_sample(uuid))
            if any(mhz != clock for mhz in clocks):
                raise RuntimeError(f"SM clock departed from requested {clock} MHz: {min(clocks)}..{max(clocks)}")
        q = statistics.quantiles(ts, n=4)
        out.append({"name": spec.case_name(case), "median_us": statistics.median(ts), "iqr_us": q[2] - q[0], "samples_us": ts, "cache": cache,
                    "min_bytes": moved, "in_bytes": in_moved, "args": facts,
                    **({"launches": launch_facts(fn, params)} if case_index is not None else {}), "copy_us": copy_floor_us(moved, sleep_cycles),
                    **({"flops": float(spec.flops(case))} if hasattr(spec, "flops") else {}),
                    "clock_samples_mhz": clocks, "torch_peak_bytes": warmup_peak,
                    "warmup_torch_workspace_peak_bytes": warmup_peak - baseline_allocated,
                    "warmup_device_retained_delta_bytes": observed_workspace})
    return {"cases": out, "total_us": sum(c["median_us"] for c in out)}


def once(prepare, spec, case_index=None, *, cases=None) -> None:
    """每个用例只调用一次（给 ncu 用：ncu 会对每次 kernel 启动做 replay）。"""
    if cases is None:
        cases = spec.CASES if case_index is None else [spec.CASES[case_index]]
    for case in cases:
        g = torch.Generator(device="cuda").manual_seed(7)
        args, _ = spec.make_args(case, g)
        with torch.cuda.nvtx.range("harness_workspace"):
            fn, params = prepare(args)
            with torch.cuda.nvtx.range("harness_solution"):
                fn(*params)
            torch.cuda.synchronize()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="本地编译 + 正确性 + 计时（九坤口径）")
    ap.add_argument("mode", choices=["check", "bench", "all", "once", "probe"])
    ap.add_argument("--problem", required=True)
    ap.add_argument("--file", type=Path, required=True)
    ap.add_argument("--arch", default=os.environ.get("HARNESS_CUDA_ARCH", "sm_90a"), help="平台编译目标未确认；wgmma 需要 sm_90a")
    ap.add_argument("--lang", choices=["cuda", "cute"], help="default: .cu → cuda, .py → cute")
    ap.add_argument("--case-index", type=int, help="select one performance case (zero-based)")
    ap.add_argument("--sanitize", choices=["synccheck", "racecheck"], action="append", default=[])
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--seed", type=int, action="append", help="replay a correctness seed (repeatable)")
    a = ap.parse_args(argv)
    if a.iters < 2:
        ap.error("--iters must be >= 2")
    if a.sanitize and a.mode not in ("all", "check"):
        ap.error("--sanitize requires all or check mode")
    spec = load_spec(a.problem)
    if a.problem == "gemm-relu":
        import re
        boundary = re.search(r"(?m)^// @dispatch (B|M|N) (\d+)$", a.file.read_text())
        if boundary:
            axis, threshold = boundary[1], int(boundary[2])
            allowed = {case[axis] for case in spec.CASES}
            if threshold not in allowed:
                ap.error("dispatch threshold outside measured dimensions")
            spec.CHECK_CASES = list(spec.CHECK_CASES) + [
                {**dict(B=33, N=65, M=37), axis: size} for size in (threshold-1, threshold, threshold+1)]
    lang = a.lang or {".cu": "cuda", ".py": "cute"}.get(a.file.suffix)
    if not lang:
        ap.error("specify --lang cuda or cute")
    if a.case_index is not None and (a.mode == "probe" or a.sanitize or not 0 <= a.case_index < len(spec.CASES)):
        ap.error("--case-index requires a valid zero-based performance case and no sanitizer")
    try:
        prepare = load_cute(a.file, a.arch) if lang == "cute" else cuda_backend(a.file, a.arch)
    except (OSError, ImportError, subprocess.SubprocessError) as e:
        print(json.dumps({"status": "DriverError", "reason": str(e)})); return 1
    except BuildError as e:
        print(json.dumps({"status": "Compile Error", "msg": str(e), "compiler": e.feedback})); return 1
    except (RuntimeError, AttributeError) as e:
        print(json.dumps({"status": "Compile Error", "msg": str(e)[-3000:]})); return 1
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    environment = {"device": props.name, "uuid": str(getattr(props, "uuid", "")),
                   "capability": [props.major, props.minor], "sm_count": props.multi_processor_count,
                   "torch": str(torch.__version__), "cuda": torch.version.cuda,
                   "cache_policy": os.getenv("HARNESS_CACHE", "platform"), "verified_sm_mhz": os.getenv("HARNESS_VERIFY_SM_MHZ"),
                   "iterations": a.iters, "warmup": 5,
                   "timing": {"kernel": "solution-only", "zero": "output-zero-and-solution"}[timing_policy()[0]],
                   "launch_sleep_cycles": timing_policy()[1],
                   "emulated_sms": int(os.getenv("HARNESS_EMULATE_SMS", "0") or 0) or None}
    if lang == "cuda":
        environment.update(arch=a.arch, nvcc=subprocess.check_output(["nvcc", "--version"], text=True).strip())
    else:
        environment["cute_arch_override"] = os.getenv("CUTE_DSL_ARCH")
        try:
            environment["cutlass_dsl"] = importlib.metadata.version("nvidia-cutlass-dsl")
        except importlib.metadata.PackageNotFoundError:
            environment["cutlass_dsl"] = None
    res: dict = {"status": "Accepted", "environment": environment, "compiler": prepare.compiler}
    try:
        probe_cases = getattr(spec, "CHECK_CASES", None) or spec.CASES[:1]
        if a.mode == "probe":
            once(prepare, spec, cases=probe_cases)
            return 0
        if a.mode == "once":
            once(prepare, spec, a.case_index)
            return 0
        if a.mode in ("check", "all"):
            holdout_path = REPO / "problems" / a.problem / "holdout.py"
            judge = None
            if a.case_index is None and holdout_path.exists():
                loader = importlib.util.spec_from_file_location("judge_holdout", holdout_path)
                judge = importlib.util.module_from_spec(loader)
                loader.loader.exec_module(judge)
            res["check"] = check(prepare, spec, a.seed, judge, a.case_index)
            if not res["check"]["ok"]:
                res["status"] = "Wrong Answer"
        if a.sanitize and res["status"] == "Accepted":
            target = [sys.executable, "-m", "harness.local", "probe", "--problem", a.problem,
                      "--file", str(a.file.resolve()), "--lang", lang, "--arch", a.arch]
            res["sanitizers"] = []
            for tool in dict.fromkeys(a.sanitize):
                evidence = probe(tool, target)
                evidence["cases"] = [spec.case_name(case) for case in probe_cases]
                res["sanitizers"].append(evidence)
                if evidence["status"] != "passed":
                    res.update(status="Synchronization Error" if evidence["status"] == "finding" else "DriverError",
                               reason=f"{tool} {evidence['status']}: {evidence['detail'][-600:]}")
                    break
        if a.mode in ("bench", "all") and res["status"] == "Accepted":
            res.update(bench(prepare, spec, a.iters, case_index=a.case_index))
    except CandidateError as e:
        res.update(status="Compile Error", msg=str(e)[-3000:])
    except RuntimeError as e:
        res.update(status="Runtime Error", msg=str(e)[-3000:])
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["status"] == "Accepted" else 1


if __name__ == "__main__":
    sys.exit(main())
