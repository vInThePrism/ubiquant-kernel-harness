"""Deterministic screening and confirmation policy, independent of worker implementations."""
import math
import os


def decide(result: dict, best_total_us: float | None, margin: float) -> str:
    """keep / tie / lose / invalid。margin 是相对噪声带。"""
    t = result.get("total_us")
    if (str(result.get("status")).upper() != "ACCEPTED" or type(t) not in (int, float)
            or not math.isfinite(t) or t <= 0):
        return "invalid"
    if "tests_passed" in result or "tests_total" in result:
        if not result.get("tests_total") or result.get("tests_passed") != result["tests_total"]:
            return "invalid"
    if best_total_us is None:
        return "keep"
    r = result["total_us"] / best_total_us
    if r < 1 - margin:
        return "keep"
    if r <= 1 + margin:
        return "tie"
    return "lose"


def run_evaluation(file, incumbent, mode, st, margin, measure, gpu_lock):
    """Screen locally, confirm against the incumbent, then return the decision evidence."""
    if mode != "platform":
        with gpu_lock:
            local = measure("local", file, "candidate")
            local["backend"] = "local"
            if mode == "local" and decide(local, st.best_total_us, margin) == "keep" and st.best_total_us:
                # B-A-A-B. Each sample runs the trusted checker and all performance cases.
                parent = incumbent
                a1 = measure("local", parent, "incumbent")
                a2 = measure("local", parent, "incumbent")
                b2 = measure("local", file, "candidate")
                samples = [local, a1, a2, b2]
                if any(decide(x, None, margin) == "invalid" for x in samples):
                    failure = next(x for x in samples if decide(x, None, margin) == "invalid")
                    return {"status": "Unconfirmed", "backend": "local",
                            "reason": f"paired recheck: {failure.get('reason') or failure.get('status')}"}
                local = max((local, b2), key=lambda x: x["total_us"]).copy()
                local["backend"] = "local"
                local["samples_us"] = [x["total_us"] for x in samples]
                local["paired_reference_us"] = min(a1["total_us"], a2["total_us"])
            if mode == "local" or decide(local, st.best_local_us, margin) == "invalid":
                return local
            gate = decide(local, st.best_local_us, margin)
            if gate != "keep":
                return {**local, "screen_decision": gate}
    result = measure("platform", file, "candidate")
    result["backend"] = "platform"
    if mode == "local+platform":
        result["local_total_us"] = local["total_us"]
        result["local_cases"] = local.get("cases", [])
    # Only spend a second slot on a provisional improvement. Preserve both observations.
    # 平台评测默认不复测：平台成绩本身就是正式成绩（内部已多次计时），复测要么再花一次名额，
    # 要么被 autosubmit 的同源码去重返回同一个提交 ID → 被判 Unconfirmed，所有提升都被丢掉
    # （2026-11-25 实测：matrix-power 2980 μs、max-pool-3d 5620 μs 都因此没成为父代）。
    confirm = os.environ.get("HARNESS_PLATFORM_CONFIRM") == "1"
    if confirm and st.best_total_us and decide(result, st.best_total_us, margin) == "keep":
        repeat = measure("platform", file, "candidate")
        result["submission_ids"] = [result.get("submission_id"), repeat.get("submission_id")]
        result["samples_us"] = [result.get("total_us"), repeat.get("total_us")]
        if not repeat.get("submission_id") or not result.get("submission_id") or result["submission_id"] == repeat["submission_id"]:
            result.update(status="Unconfirmed", reason=repeat.get("reason") or "missing distinct submission IDs")
        elif decide(repeat, st.best_total_us, margin) == "invalid":
            result.update(status="Unconfirmed", reason=str(repeat.get("status")))
        elif repeat["total_us"] >= result["total_us"]:
            result.update({k: repeat.get(k) for k in ("total_us", "points", "cases", "url")})
    return result
