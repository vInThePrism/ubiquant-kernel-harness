"""SSH client for the existing JSON-producing GPU evaluators.

连接策略（2026-11-26 练习赛的教训：master 断开后 BatchMode 无法再输密码，整轮搜索退出）：
- 每次请求前检查 SSH 复用连接（ControlMaster）是否存活，断了就用密钥重建；
- 连接类错误按退避重试，直到 HARNESS_SSH_RETRY_S（默认 900 秒）用完；
- 仍连不上时返回 status=InfraError，驱动把这一轮记为 infra，不算 agent 的失败。
"""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
import zipfile

CONNECTION_ERRORS = ("broken pipe", "permission denied", "connection reset", "connection closed",
                     "connection refused", "network is unreachable", "timed out", "timeout",
                     "could not resolve", "no route to host", "mux_client", "control socket",
                     "kex_exchange_identification", "ssh_dispatch_run_fatal", "host key verification")


class RemoteUnavailable(RuntimeError):
    """SSH 层面的失败：与候选源码无关。"""


def encode(data):
    return base64.b64encode(data).decode("ascii")


def is_connection_error(text):
    text = str(text or "").lower()
    return any(marker in text for marker in CONNECTION_ERRORS)


class RemoteGpu:
    def __init__(self, host, python, repo, slug):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]*", host):
            raise ValueError("remote GPU host must be an SSH alias or user@host")
        self.host = host
        self.socket = os.getenv("HARNESS_GPU_CONTROL_PATH") or str(
            Path(tempfile.gettempdir()) / f"kernel-harness-{os.getuid()}-{host}.sock")
        self.retry_s = float(os.getenv("HARNESS_SSH_RETRY_S", "900"))
        self.options = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                        "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
                        "-o", "ServerAliveCountMax=4"]
        self.command = ["ssh", "-S", self.socket, "-o", "ControlMaster=no", *self.options, host,
                        shlex.join([python, "-c", Path(__file__).with_name("remote_worker.py").read_text()])]
        self.env = {key: os.environ[key] for key in ("HARNESS_TIMING", "HARNESS_LAUNCH_SLEEP_CYCLES",
                                                     "HARNESS_NCU_CACHE", "HARNESS_NCU_CLOCK", "HARNESS_NCU_RULES",
                                                     "HARNESS_NCU_COLD", "HARNESS_EMU_HOLD_MS",
                                                     "HARNESS_EMU_WAIT_US", "HARNESS_EMU_COPY_MB")
                    if key in os.environ}
        self.runtime = self.request({"action": "probe"}, 45)["runtime"]
        self.ncu_unavailable = None
        package = io.BytesIO()
        paths = [repo / "harness/__init__.py", Path(__file__).with_name("remote_worker.py")]
        for directory in ("local", "profile", "lint"):
            paths.extend(sorted((repo / "harness" / directory).rglob("*.py")))
        paths.extend(sorted((repo / "problems" / slug).glob("*.py")))
        with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                if path.is_file():
                    entry = zipfile.ZipInfo(path.relative_to(repo).as_posix())
                    archive.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        data = package.getvalue()
        self.bundle = encode(data)
        self.bundle_id = hashlib.sha256(data).hexdigest()
        self.emulation = self.setup_emulation()

    # ---- 大卡模拟 H20 ---------------------------------------------------------------
    def setup_emulation(self) -> dict | None:
        """GPU 机 SM 比 H20（78）多且不是 H20 时，默认把计时区限制在 78 个 SM（HARNESS_EMULATE_SMS=0 关闭，
        设成别的数就用那个数）。先在远端自检：占位后 kernel 实际只用到目标数量的 SM 才启用。"""
        explicit = os.getenv("HARNESS_EMULATE_SMS")
        sms = int(self.runtime.get("sm_count") or 0)
        device = str(self.runtime.get("device", ""))
        if explicit is not None:
            target = int(explicit or 0)
        else:
            target = 78 if sms > 78 and "H20" not in device else 0
        if target <= 0 or (sms and target >= sms):
            self.env.pop("HARNESS_EMULATE_SMS", None)
            return None
        check = self.emu_check(target)
        if not check.get("ok"):
            self.env.pop("HARNESS_EMULATE_SMS", None)
            return {"enabled": False, "target_sms": target, "device": device, **check}
        self.env["HARNESS_EMULATE_SMS"] = str(target)
        return {"enabled": True, "target_sms": target, "device": device, **check}

    def emu_check(self, target: int) -> dict:
        request = dict(action="emu_check", bundle_id=self.bundle_id, timeout=600,
                       env={**self.env, "HARNESS_EMULATE_SMS": str(target)})
        try:
            response = self.request(request, 900)
            if response.get("status") == "bundle-missing":
                response = self.request({**request, "bundle": self.bundle}, 900)
            return response.get("result") or {"ok": False, "detail": "no result"}
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            return {"ok": False, "detail": str(exc)[:500]}

    # ---- connection management -------------------------------------------------
    def master_alive(self):
        check = subprocess.run(["ssh", "-S", self.socket, "-O", "check", self.host],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
        return check.returncode == 0

    def ensure_master(self):
        """断了就用密钥重建复用连接。输出全部丢弃：保持 pipe 打开会让 subprocess 永远等不到 EOF。"""
        try:
            if self.master_alive():
                return True
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            os.unlink(self.socket)
        except OSError:
            pass
        with tempfile.TemporaryFile("w+") as err:
            try:
                code = subprocess.run(["ssh", "-M", "-S", self.socket, "-fnNT", *self.options, self.host],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
                                      timeout=40).returncode
            except subprocess.TimeoutExpired:
                return False
            err.seek(0)
            self.last_master_error = err.read()[-400:]
        return code == 0

    def _once(self, request, timeout):
        process = subprocess.run(self.command, input=json.dumps(request), capture_output=True,
                                 text=True, timeout=timeout)
        try:
            response = json.loads(process.stdout)
        except ValueError:
            message = (process.stderr or process.stdout)[-1200:] or "SSH worker returned no JSON"
            if process.returncode == 255 or is_connection_error(message):
                raise RemoteUnavailable(message) from None
            raise RuntimeError(message) from None
        if process.returncode or response.get("error"):
            raise RuntimeError(response.get("error") or process.stderr[-1200:])
        return response

    def request(self, request, timeout):
        deadline = time.monotonic() + self.retry_s
        delay, attempt = 5, 0
        while True:
            attempt += 1
            try:
                self.ensure_master()
                return self._once(request, timeout)
            except (RemoteUnavailable, subprocess.TimeoutExpired, OSError) as exc:
                if isinstance(exc, subprocess.TimeoutExpired) and request.get("action") != "probe":
                    # 远端卡住（例如死循环 kernel）不是连接问题。
                    raise RuntimeError(f"remote evaluation exceeded {timeout} s") from None
                message = str(exc)
                if time.monotonic() + delay > deadline:
                    hint = getattr(self, "last_master_error", "")
                    raise RemoteUnavailable(f"remote GPU unreachable after {attempt} attempts: {message[-300:]}"
                                            + (f" | master: {hint.strip()}" if hint else "")) from None
                print(json.dumps({"gpu_ssh": "retry", "attempt": attempt, "wait_s": delay,
                                  "error": message.strip()[-160:]}, ensure_ascii=False), file=sys.stderr, flush=True)
                from . import progress
                progress.set_phase(f"H20 连不上，第 {attempt} 次重试（{delay}s 后）：{message.strip()[-80:]}")
                time.sleep(delay)
                delay = min(delay * 2, 120)

    # ---- parameter sweep -----------------------------------------------------------
    def sweep(self, cfg, sources, case_index=None, reference=None):
        """sources: [bytes]。返回与 sources 同序的结果列表，以及可选的冠军同次重测结果。"""
        variants = [{"source": encode(code), "sha": hashlib.sha256(code).hexdigest()} for code in sources]
        timeout = 300 + 150 * len(sources)
        request = dict(action="sweep", variants=variants, bundle_id=self.bundle_id, problem=cfg.slug,
                       lang=cfg.lang, case_index=case_index, sanitizers=[], timeout=600, env=self.env,
                       jobs=int(os.getenv("HARNESS_SWEEP_JOBS", "8")))
        if reference is not None:
            code = Path(reference).read_bytes()
            request.update(reference=encode(code), reference_sha=hashlib.sha256(code).hexdigest())
        try:
            response = self.request(request, timeout + 300)
            if response.get("status") == "bundle-missing":
                response = self.request({**request, "bundle": self.bundle}, timeout + 300)
            results = response.get("variants")
            if not isinstance(results, list) or [r.get("sha") for r in results] != [v["sha"] for v in variants]:
                raise RuntimeError("SSH worker returned sweep results for different sources")
        except RemoteUnavailable as exc:
            return {"status": "InfraError", "reason": str(exc)}
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            return {"status": "DriverError", "reason": str(exc)}
        return {"status": "ok", "results": [r["result"] for r in results], "reference": response.get("reference")}

    # ---- evaluation --------------------------------------------------------------
    def evaluate(self, cfg, file, action="benchmark", case_index=None, reference=None):
        if action == "profile" and self.ncu_unavailable:
            return {"status": "unavailable", "detail": self.ncu_unavailable}
        source = file.read_bytes()
        sha = hashlib.sha256(source).hexdigest()
        timeout = 600 + 180 * len(cfg.sanitizers)
        if action == "profile":
            timeout = int(os.getenv("HARNESS_NCU_TIMEOUT_S", "1500"))   # 主指标 + 规则 section + 冷 L2 三次 ncu
        request = dict(action=action, source=encode(source), source_sha=sha, bundle_id=self.bundle_id,
                       problem=cfg.slug, lang=cfg.lang, case_index=case_index, sanitizers=cfg.sanitizers,
                       timeout=timeout, env=self.env)
        if reference is not None and action == "benchmark":
            code = Path(reference).read_bytes()
            request.update(reference=encode(code), reference_sha=hashlib.sha256(code).hexdigest())
            timeout *= 2
        try:
            response = self.request(request, timeout + 300)
            if response.get("status") == "bundle-missing":
                response = self.request({**request, "bundle": self.bundle}, timeout + 300)
            if response.get("source_sha") != sha or not isinstance(response.get("result"), dict):
                raise RuntimeError("SSH worker returned evidence for a different source")
        except RemoteUnavailable as exc:
            return {"status": "InfraError", "detail": str(exc), "reason": str(exc)}
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            return {"status": "unavailable" if action == "profile" else "DriverError",
                    "detail": str(exc), "reason": str(exc)}
        result = response["result"]
        if action == "profile" and result.get("status") != "collected":
            detail = result.get("detail", "")
            if any(message in detail for message in ("ERR_NVGPUCTRPERM", "ncu 无 GPU", "metric query missing",
                                                      "No such file or directory: 'ncu'")):
                self.ncu_unavailable = detail
        for item in (result, response.get("reference")):
            if isinstance(item, dict) and "environment" in item:
                item["environment"]["remote_runtime"] = self.runtime
                item["environment"]["remote_bundle"] = self.bundle_id
        if isinstance(response.get("reference"), dict):
            ref = response["reference"]
            if str(ref.get("status")).upper() == "ACCEPTED" and ref.get("cases"):
                result["reference_sha"] = response.get("reference_sha")
                result["reference_total_us"] = ref.get("total_us")
                result["reference_cases"] = [{k: v for k, v in case.items() if k != "samples_us"}
                                             for case in ref["cases"]]
            else:
                result["reference_error"] = ref.get("reason") or ref.get("detail") or ref.get("status")
        if result.get("detail") and not result.get("reason"):
            result["reason"] = result["detail"]
        return result
