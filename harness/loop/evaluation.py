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


def submit_bar_us(reference: float, samples=()) -> float:
    """A 轨上候选至少要比冠军快多少 μs 才送平台。默认 0：同一次调用里比冠军快就交。

    2026-11-26 起不卡门槛（排行榜上差距 4–17%，提交名额用不完）。要恢复门槛：
    HARNESS_SUBMIT_MIN_PCT=0.3 HARNESS_SUBMIT_MIN_US=0.5 HARNESS_SUBMIT_USE_SPREAD=1。
    """
    pct = float(os.getenv("HARNESS_SUBMIT_MIN_PCT", "0")) / 100
    floor = float(os.getenv("HARNESS_SUBMIT_MIN_US", "0"))
    spread = 0.0
    if os.getenv("HARNESS_SUBMIT_USE_SPREAD") == "1":
        values = [v for v in samples if isinstance(v, (int, float))]
        spread = max(values) - min(values) if len(values) >= 2 else 0.0
    return max(pct * reference, floor, spread)


def case_bar_us(reference: float) -> float:
    """单用例预筛的门槛。默认 0：目标用例比冠军同用例快就跑全套。"""
    pct = float(os.getenv("HARNESS_SUBMIT_MIN_PCT", "0")) / 100
    return max(pct * reference, float(os.getenv("HARNESS_SUBMIT_MIN_CASE_US", "0")))


def per_case_gain(result: dict) -> float:
    """逐用例比较，剔除变化在抖动范围内的用例后，候选合计比冠军省多少 μs（负数=更慢）。

    只改了目标用例时，没改动的用例在同一次调用里也会各抖 ±0.5%，总时间可能把真实提升盖掉
    （2026-11-26 rms-norm：#3 快 0.56 μs/2.2%，总时间只快 0.48 μs）。抖动阈值 HARNESS_CASE_NOISE_PCT（默认 1%）。
    """
    ref = {c.get("name"): c.get("median_us") for c in result.get("reference_cases") or []}
    noise = float(os.getenv("HARNESS_CASE_NOISE_PCT", "1")) / 100
    gain, counted = 0.0, 0
    for case in result.get("cases") or []:
        r, t = ref.get(case.get("name")), case.get("median_us")
        if not isinstance(r, (int, float)) or not isinstance(t, (int, float)) or r <= 0:
            continue
        d = r - t
        if abs(d) >= max(noise * r, 0.1):
            gain += d
            counted += 1
    return gain if counted else 0.0


def review_gate(review, decision_policy: str | None = None) -> tuple[str, dict]:
    """送官网前的多条件成对复测（harness.review）。返回 (gate, report)。

    review() 跑完 measure 并返回 paired.confirm 的报告。decision 为 keep_for_official 放行，discard 拦下；
    retest（条件一胜一负、轮数不足）按 HARNESS_REVIEW_ON_RETEST：submit（默认，按迭代审查指南用一次官网试投裁决）或 hold。"""
    report = review()
    decision = report.get("decision")
    if decision == "keep_for_official":
        return "keep", report
    if decision == "retest" and (decision_policy or os.getenv("HARNESS_REVIEW_ON_RETEST", "submit")) == "submit":
        return "keep", report
    return "lose", report


def run_evaluation(file, incumbent, mode, st, margin, measure, gpu_lock, *, before_platform=None, targeted=None,
                   review=None, promote=None):
    """Screen locally, confirm against the incumbent, then return the decision evidence."""
    if mode != "platform":
        with gpu_lock:
            if targeted is not None:
                screen = targeted()
                if screen.get("screen_decision") != "keep":
                    return screen
            local = measure("local", file, "candidate")
            local["backend"] = "local"
            if (mode == "local" and incumbent is not None and st.best_total_us
                    and decide(local, st.best_total_us, margin) == "keep"):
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
                # 审查统计：B-A-A-B 两对（A1-B1、A2-B2）的节省量，附胜轮与波动，只记录不参与决策
                from harness.review.paired import summarize_pairs
                local["review"] = summarize_pairs([a1["total_us"], a2["total_us"]],
                                                  [samples[0]["total_us"], b2["total_us"]])
            if mode == "local" or decide(local, st.best_local_us, margin) == "invalid":
                return local
            # 有同一次调用里重测的冠军时只和它比；否则退回基线时测到的冠军时间。
            reference = local.get("reference_total_us") or st.best_local_us
            samples = getattr(st, "champion_samples", None)
            if samples is not None and local.get("reference_total_us"):
                samples.append(local["reference_total_us"])
            bar = submit_bar_us(reference, samples or ()) if reference else 0.0
            gate = decide(local, reference, bar / reference if reference else 0)
            if gate != "keep" and bar == 0 and per_case_gain(local) > 0:
                gate = "keep"
                local["gate_rule"] = f"逐用例：剔除 ±1% 内的抖动后省 {per_case_gain(local):.2f} μs"
            local["screen_reference_us"] = reference
            local["submit_bar_us"] = bar
            if gate != "keep":
                return {**local, "screen_decision": gate}
            if review is not None and incumbent is not None:
                gate, report = review_gate(review)
                local["review_confirm"] = report
                if gate != "keep":
                    return {**local, "screen_decision": gate,
                            "reason": f"paired review: {report.get('decision')}"}
    result = before_platform() if before_platform is not None else None
    if result is None:
        result = measure("platform", file, "candidate")
    result["backend"] = "platform"
    if mode == "local+platform":
        result["local_total_us"] = local["total_us"]
        if "review_confirm" in local:
            result["review_confirm"] = local["review_confirm"]
        result["local_cases"] = local.get("cases", [])
    # Only spend a second slot on a provisional improvement. Preserve both observations.
    # 平台评测默认不复测：平台成绩本身就是正式成绩（内部已多次计时），复测要么再花一次名额，
    # 要么被 autosubmit 的同源码去重返回同一个提交 ID → 被判 Unconfirmed，所有提升都被丢掉
    # （2026-11-25 实测：matrix-power 2980 μs、max-pool-3d 5620 μs 都因此没成为父代）。
    confirm = os.environ.get("HARNESS_PLATFORM_CONFIRM") == "1"
    if promote is not None and not confirm:
        # ForgeKernel 晋级规则（driver.forgekernel_promotion）：BETTER 才保留，UNCERTAIN 同源码复测一次
        return promote(result, lambda: measure("platform", file, "repeat"))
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
