"""Run the trusted evaluation bundle in a private cache on the SSH GPU host."""
import base64
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import signal
import subprocess
import sys
import tempfile
import time
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def runtime():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch cannot access an NVIDIA GPU")
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    query = lambda *args: subprocess.check_output(args, text=True, timeout=15).strip()
    return {
        "device": device.name,
        "sm_count": device.multi_processor_count,
        "uuid": str(getattr(device, "uuid", "") or query(
            "nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader")),
        "driver": query("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        "nvcc": query("nvcc", "--version"),
        "python": sys.version,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "settings": {key: os.getenv(key) for key in (
            "CUDA_VISIBLE_DEVICES", "HARNESS_CUDA_ARCH", "HARNESS_CACHE",
            "HARNESS_VERIFY_SM_MHZ", "CUTE_DSL_ARCH")},
    }


def install_bundle(cache, bundle_id, encoded):
    data = base64.b64decode(encoded, validate=True)
    if digest(data) != bundle_id:
        raise ValueError("evaluation bundle checksum mismatch")
    with tempfile.TemporaryDirectory(dir=cache) as staging:
        target = Path(staging) / "bundle"
        target.mkdir()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for entry in archive.infolist():
                path = PurePosixPath(entry.filename)
                if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
                    raise ValueError("invalid evaluation bundle path")
                destination = target.joinpath(*path.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(entry))
        target.rename(cache / bundle_id)


def evaluate(request):
    if request["action"] == "probe":
        return {"runtime": runtime()}
    bundle_id = request["bundle_id"]
    if not re.fullmatch(r"[a-f0-9]{64}", bundle_id):
        raise ValueError("invalid evaluation bundle ID")
    cache = Path.home() / ".cache" / "kernel-harness-worker"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    bundle = cache / bundle_id
    with (cache / "gpu.lock").open("a") as lock:
        deadline = time.monotonic() + 240
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("remote GPU lock timed out")
                time.sleep(0.5)
        if not bundle.is_dir():
            if "bundle" not in request:
                return {"status": "bundle-missing"}
            install_bundle(cache, bundle_id, request["bundle"])

        if request["action"] == "emu_check":
            # 大卡模拟 H20：占位状态下 kernel 实际能用几个 SM、拷贝带宽前后对比
            proc = subprocess.run([sys.executable, "-m", "harness.local.emu_h20", "--check"], cwd=bundle,
                                  capture_output=True, text=True, timeout=request.get("timeout", 600),
                                  env=request_env(request))
            payload = next((json.loads(line) for line in reversed(proc.stdout.splitlines())
                            if line.startswith("{")), None)
            return {"result": payload or {"ok": False, "detail": (proc.stderr or proc.stdout)[-800:]}}
        suffix = {"cuda": ".cu", "cute": ".py"}[request["lang"]]
        if request["action"] == "sweep":
            return sweep(bundle, request, suffix)
        source, sha = store_source(bundle, request["source"], request["source_sha"], suffix)
        payload = run_local(bundle, request, source, request["action"],
                            "all" if request["action"] == "benchmark" else "once")
        response = {"source_sha": sha, "result": payload}
        if (request["action"] == "benchmark" and request.get("reference")
                and str(payload.get("status")).upper() == "ACCEPTED"):
            # 冠军在同一次调用里紧接着重测，候选只和这次的冠军比（同卡、同时钟、同负载）。
            reference, reference_sha = store_source(bundle, request["reference"], request["reference_sha"], suffix)
            response["reference_sha"] = reference_sha
            response["reference"] = run_local(bundle, {**request, "sanitizers": []}, reference, "benchmark", "bench")
        return response


def sweep(bundle, request, suffix):
    """一次调用里编译、校验并计时所有参数组合。CUDA 先并行编译（最多 8 路），再串行上 GPU。"""
    sources = [store_source(bundle, item["source"], item["sha"], suffix) for item in request["variants"]]
    if request["lang"] == "cuda":
        arch = os.getenv("HARNESS_CUDA_ARCH", "sm_90a")
        script = ("import sys; from pathlib import Path; from harness.local.compiler import build_cuda\n"
                  "try: build_cuda(Path(sys.argv[1]), sys.argv[2], Path('build'))\n"
                  "except Exception: pass")
        pending = [path for path, _ in sources]
        running = []
        while pending or running:
            # 并行编译数由 Mac 端 HARNESS_SWEEP_JOBS 决定，但不超过远端 CPU 核数
            while pending and len(running) < max(1, min(int(request.get("jobs", 8)), os.cpu_count() or 1)):
                running.append(subprocess.Popen([sys.executable, "-c", script, str(pending.pop(0)), arch], cwd=bundle,
                                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                                env=request_env(request)))
            running[0].wait(timeout=request["timeout"])
            running = [proc for proc in running if proc.poll() is None]
    results = []
    for path, sha in sources:
        try:
            payload = run_local(bundle, {**request, "sanitizers": []}, path, "benchmark", "all")
        except subprocess.TimeoutExpired:
            payload = {"status": "Time Limit Exceeded", "reason": "variant exceeded the evaluation timeout"}
        for case in payload.get("cases") or []:
            case.pop("samples_us", None)
        results.append({"sha": sha, "result": payload})
    response = {"variants": results}
    if request.get("reference"):
        reference, reference_sha = store_source(bundle, request["reference"], request["reference_sha"], suffix)
        response["reference"] = run_local(bundle, {**request, "sanitizers": []}, reference, "benchmark", "bench")
    return response


def store_source(bundle, encoded, expected, suffix):
    code = base64.b64decode(encoded, validate=True)
    sha = digest(code)
    if sha != expected:
        raise ValueError("candidate source checksum mismatch")
    source = bundle / (sha + suffix)
    if not source.exists() or digest(source.read_bytes()) != sha:
        source.write_bytes(code)
    return source, sha


def run_local(bundle, request, source, action, mode):
    args = ["--problem", request["problem"], "--file", str(source), "--lang", request["lang"]]
    index = request.get("case_index")
    if index is not None:
        args += ["--case-index", str(index)]
    local = [sys.executable, "-m", "harness.local"]
    if action == "profile":
        command = [sys.executable, "-m", "harness.profile", "--json", "--nvtx-range",
                   "harness_solution", "--", *local, "once", *args]
    elif action == "benchmark":
        command = [*local, mode, *args]
        for sanitizer in request["sanitizers"]:
            command += ["--sanitize", sanitizer]
    else:
        raise ValueError("unknown evaluation action")
    env = request_env(request)
    with subprocess.Popen(command, cwd=bundle, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True, env=env) as process:
        try:
            stdout, stderr = process.communicate(timeout=request["timeout"])
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise
    for line in reversed(stdout.splitlines()):
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if isinstance(payload, dict):
            break
    else:
        payload = {"status": "unavailable" if action == "profile" else "DriverError",
                   "detail": (stderr or stdout)[-1200:]}
    if process.returncode and str(payload.get("status")).lower() in {"accepted", "collected"}:
        raise RuntimeError(f"GPU evaluator exited {process.returncode}")
    return payload


def request_env(request):
    return {**os.environ, **{key: str(value) for key, value in (request.get("env") or {}).items()
                             if key in ALLOWED_ENV}}


ALLOWED_ENV = ("HARNESS_TIMING", "HARNESS_LAUNCH_SLEEP_CYCLES", "HARNESS_CACHE", "HARNESS_CUDA_ARCH",
               "HARNESS_NCU_CACHE", "HARNESS_NCU_CLOCK", "HARNESS_NCU_RULES", "HARNESS_NCU_COLD",
               "HARNESS_EMULATE_SMS", "HARNESS_EMU_HOLD_MS", "HARNESS_EMU_WAIT_US", "HARNESS_EMU_COPY_MB")


if __name__ == "__main__":
    os.environ["PATH"] += os.pathsep + "/usr/local/cuda/bin"
    try:
        print(json.dumps(evaluate(json.load(sys.stdin)), allow_nan=False))
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
        print(json.dumps({"error": str(exc)}))
        sys.exit(1)
