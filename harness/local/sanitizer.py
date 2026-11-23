"""Separate correctness probe. Instrumented runs never supply benchmark timings."""
import subprocess


def probe(tool, target):
    if tool not in ("racecheck", "synccheck"):
        raise ValueError("unsupported Compute Sanitizer tool")
    cmd = ["compute-sanitizer", "--tool", tool, "--error-exitcode", "86", *target]
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"tool": tool, "status": "unavailable", "detail": str(exc)}
    log = proc.stdout + proc.stderr
    if proc.returncode == 86:
        status = "finding"
    elif proc.returncode != 0:
        status = "unavailable"
    elif tool == "synccheck" and "ERROR SUMMARY: 0 errors" in log:
        status = "passed"
    elif tool == "racecheck" and "RACECHECK SUMMARY: 0 hazards displayed" in log:
        status = "passed"
    elif tool == "racecheck" and "RACECHECK SUMMARY:" in log:
        status = "finding"
    else:
        status = "unavailable"
    return {"tool": tool, "status": status, "exit_code": proc.returncode, "detail": log[-4000:]}
