"""Bind schedule, build and hardware evidence to one candidate and measurement scope."""
from harness.profile.paired import compare
import hashlib
from harness.sol.calc import analyze
from harness.sol.problems import REGISTRY
from harness.sol.specs import H20


# Counter families surfaced in child-minus-parent lines. occupancy/shared_mem/waves explain the common
# "fewer stalls but slower" outcome of deeper pipelines (more smem per CTA -> fewer resident CTAs).
DELTA_TERMS = ("register", "dram__bytes", "stall", "local_ld", "duration", "occupancy", "shared_mem", "waves",
               "warps_active")


def task_contract(cfg):
    files = [cfg.dir / "local.py", cfg.dir / "problem.toml", *sorted((cfg.dir / "spec").rglob("*"))]
    return {"problem": cfg.slug, "contest": cfg.contest, "reference_files": {
        str(f.relative_to(cfg.dir)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()}}


def select_case(cases, reference_cases):
    previous = {c["name"]: c["median_us"] for c in reference_cases if "median_us" in c}
    def priority(item):
        _, case = item
        us = case["median_us"]
        return max(0, us - previous.get(case["name"], us)), us
    return max(enumerate(cases), key=priority)


def collect_feedback(cfg, source, schedule, observations, mode, profile_fn, previous_cases=(), parent_source=None,
                     prefer_index=None):
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    local = next((o["result"] for o in observations if o["role"] == "candidate" and o["worker"] == "local"
                  and o["source_sha"] == sha), {})
    platform = next((o["result"] for o in observations if o["role"] == "candidate" and o["worker"] == "platform"
                     and o["source_sha"] == sha), {})
    targeted = next((o["result"] for o in observations if o["worker"] == "local-target"
                     and o["source_sha"] == sha), {})
    cases = local.get("cases") or []
    env = local.get("environment") or {}
    compiler = (local or targeted).get("compiler") or {"status": "unavailable", "detail": "build artifacts not exposed"}
    if local and not local.get("compiler") and str(local.get("status")).upper().replace(" ", "_") == "COMPILE_ERROR":
        compiler = {"status": "error", "tool": cfg.lang, "log": local.get("msg") or local.get("reason") or "no diagnostic returned"}
    if not local and str(platform.get("status")).upper().replace(" ", "_") == "COMPILE_ERROR":
        compiler = {"status": "error", "tool": "platform", "log": platform.get("reason") or platform.get("error") or "no diagnostic returned"}
    profile = {"status": "unavailable", "detail": "no verified local case timings"}
    if mode != "platform" and cases and str(local.get("status")).upper() == "ACCEPTED":
        official = {case.get("name"): case.get("runtime_us", 0) for case in platform.get("cases") or []}
        if official and not previous_cases:
            index, case = max(enumerate(cases), key=lambda item: (
                official.get(item[1]["name"], 0), item[1]["median_us"]))
        else:
            index, case = select_case(cases, previous_cases)
        if isinstance(prefer_index, int) and 0 <= prefer_index < len(cases):
            # agent 预测了某个用例的指标变化 / 本轮只针对一个用例：就 profile 那个用例，复盘才对得上
            index, case = prefer_index, cases[prefer_index]
        profile = profile_fn(cfg, source, index, case)
        profile.update(case=case["name"], case_index=index, device=env.get("device"), uuid=env.get("uuid"), source_sha=sha)
    result = dict(source_sha=sha, task=task_contract(cfg), schedule=schedule, compiler=compiler, profile=profile,
                  sanitizers=local.get("sanitizers", []))
    if parent_source and schedule:
        from harness.schedule import ScheduleError, lower, schedule_delta
        try:
            _, parent_schedule = lower(parent_source.read_text(), cfg.lang)
        except (OSError, ValueError, ScheduleError):
            parent_schedule = None
        if delta := schedule_delta(parent_schedule, schedule):
            result["schedule_delta"] = delta
    if profile.get("status") == "collected":
        from harness.loop.diagmem import dead_for
        from harness.profile.memdiag import diagnose, fingerprint
        result["fingerprint"] = fingerprint(profile, case)
        result["diagnosis"] = diagnose(result["fingerprint"], dead_for(cfg.dir, case.get("name")))
    if parent_source and profile.get("status") == "collected":
        parent = profile_fn(cfg, parent_source, index, case)
        parent.update(source_sha=hashlib.sha256(parent_source.read_bytes()).hexdigest(), case=case["name"])
        result["parent_profile"] = parent
        result["launch_deltas"] = compare(parent, profile)
        if parent.get("status") == "collected":
            result["parent_fingerprint"] = fingerprint(parent, case)
    sites = compiler.get("sass", {}).get("static_sites", {})
    for launch in profile.get("launches", []):
        symbol = launch["kernel"]
        launch["confirmed_static_and_executed"] = {
            op: count for op, count in launch.get("executed_opcodes", {}).items()
            if count > 0 and sites.get(symbol, {}).get(op, 0) > 0}
    # The H20 model is scoped to platform measurements or an identified local H20.
    measured = platform if platform else local
    if (platform or "H20" in (env.get("device") or "")) and cfg.slug in REGISTRY:
        times = {c["name"]: c.get("runtime_us") or c.get("median_us") for c in measured.get("cases", [])}
        times = {k: v for k, v in times.items() if isinstance(v, (float, int)) and v > 0}
        if times:
            result["roofline"] = analyze(REGISTRY[cfg.slug], H20, times)
    return result


def sass_memory_summary(static_sites, functions):
    """无计数器时的访存证据：读写是否向量化、有没有溢出、寄存器与共享内存占用。"""
    rows = []
    for symbol, ops in static_sites.items():
        widths = {k: v for k, v in ops.items() if "." in k and k.split(".")[0] in ("LDG", "STG", "LDL", "STL", "LDS", "STS")}
        if not widths:
            continue
        resources = functions.get(symbol, {})
        extra = ""
        if resources:
            extra = (f" | {resources.get('registers', '?')} 寄存器, smem {resources.get('static_smem_bytes', 0)} B"
                     + (f", 溢出 {resources.get('spill_store_bytes', 0)}/{resources.get('spill_load_bytes', 0)} B"
                        if resources.get("spill_store_bytes") or resources.get("spill_load_bytes") else ""))
        flags = []
        if widths.get("LDG.32", 0) > widths.get("LDG.128", 0) and widths.get("LDG.32", 0) >= 4:
            flags.append("全局读多为标量")
        if any(k.startswith(("LDL", "STL")) for k in widths):
            flags.append("有 local memory 访问")
        rows.append(f"  {symbol[:70]} {dict(sorted(widths.items()))}{extra}" + (f" ⚠ {'，'.join(flags)}" if flags else ""))
    return rows


def compact(feedback):
    schedule, build, profile = (feedback[k] for k in ("schedule", "compiler", "profile"))
    lines = [f"source {feedback['source_sha'][:12]}"]
    if schedule:
        alg = schedule["plan"]["algorithm"]
        lines.append(f"{alg['family']} / {alg['partition']}, declared shared={schedule['declared_shared_bytes']} B")
        if schedule.get("pipelines") or schedule.get("reg_total"):
            roles = ", ".join(f"{k}=w{r['warp0']}+{r['warps']}" + (f"@{r['regs']}r" if r["regs"] else "")
                              for k, r in schedule["roles"].items())
            pipes = ", ".join(f"{k}:{p['stages']}x{p['bytes_per_stage']}B {p['copy']} {p['producer']}->{p['consumer']}"
                              for k, p in schedule["pipelines"].items())
            lines.append(f"roles {roles}; pipelines {pipes or 'none'}; smem {schedule['total_shared_bytes']} B "
                         f"x {schedule['ctas_per_sm']} CTA/SM; reg baseline {schedule['reg_baseline']}")
        for adv in schedule.get("advisories", []):
            lines.append(f"advisory {adv['pipeline']}: {adv['in_flight_bytes_per_sm']} B in flight/SM < "
                         f"{adv['needed_bytes_per_sm']} B to hide HBM latency; consider >= {adv['suggested_min_stages']} stages "
                         f"({adv['note']})")
    lines.append(f"compiler {build.get('tool', '')}: {build.get('status', 'JIT')}")
    if build.get("diagnostics") or build.get("status") == "error":
        lines.append(str(build.get("diagnostics") or build.get("log"))[:600])
    for symbol, resources in list(build.get("functions", {}).items())[:3]:
        lines.append(f"ptxas {symbol[:80]} {resources}")
    ptx = build.get("ptx", {})
    if ptx.get("mechanisms"):
        lines.append("embedded PTX " + ", ".join(ptx["mechanisms"][:6]))
    sass = build.get("sass", {})
    for symbol, ops in list(sass.get("static_sites", {}).items())[:3]:
        sites = {k: v for k, v in ops.items() if k.startswith(("HGMMA", "QGMMA", "IGMMA", "UTMA", "HMMA"))}
        if sites:
            lines.append(f"binary static sites {symbol[:80]} {sites}")
    memory_summary = sass_memory_summary(sass.get("static_sites", {}), build.get("functions", {}))
    if memory_summary:
        lines.append("SASS 访存（静态指令数；.128=向量化，.32=标量；LDL/STL=溢出）:")
        lines.extend(memory_summary[:6])
    for spec in build.get("specializations", []):
        if spec["status"] == "error":
            lines.append(f"JIT {spec['signature'][:160]} {spec['message'][:400]}")
            break
    for check in feedback.get("sanitizers", []):
        lines.append(f"{check['tool']} {check['status']} on {check['cases']}")
    roof = feedback.get("roofline", {})
    measured = [r for r in roof.get("cases", []) if "runtime_us" in r]
    if measured:
        r = max(measured, key=lambda row: row["runtime_us"])
        lines.append(f"H20 model ({roof['compute_dtype']}, provisional peaks) {r['case']} "
                     f"{r['runtime_us']:.1f} us, model SOL {r['pct_sol']:.1f}%")
    lines.append(f"NCU {profile.get('case', '')}: {profile['status']} {profile.get('detail', '')[:400]}")
    if feedback.get("diagnosis"):
        # 精简诊断块（memdiag）：一行结论 + 3–4 个关键指标 + ncu 规则 + 源码热点 + 处方，代替逐 launch 的原始假设
        from harness.profile.memdiag import render
        for launch in sorted(profile.get("launches", []), key=lambda row: -row["metrics"]["gpu__time_duration.sum"])[:3]:
            lines.append(f"launch {launch['launch_id']} {launch['kernel'][:100]} "
                         f"{launch['metrics']['gpu__time_duration.sum']:.1f} us")
        lines.append(render(feedback["diagnosis"], feedback.get("fingerprint"), profile.get("ncu_rules"),
                            profile.get("hotspots")))
        return _tail(feedback, lines)
    for launch in sorted(profile.get("launches", []), key=lambda row: -row["metrics"]["gpu__time_duration.sum"])[:3]:
        lines.append(f"launch {launch['launch_id']} {launch['kernel'][:100]} {launch['class']}, "
                     f"{launch['metrics']['gpu__time_duration.sum']:.1f} us")
        executed = {k: v for k, v in launch.get("executed_opcodes", {}).items()
                    if k.startswith(("HGMMA", "IGMMA", "QGMMA", "UTMA")) and v > 0}
        if executed:
            lines.append(f"executed opcodes on this launch: {executed}")
        for finding in launch["hypotheses"][:2]:
            lines.append(f"{finding['observed']} → {finding['hypothesis']}. Alternative: {finding['alternative']}. Test: {finding['experiment']}")
    return _tail(feedback, lines)


def _tail(feedback, lines):
    if feedback.get("schedule_delta"):
        lines.append("schedule child vs parent: " + ", ".join(
            f"{k} {v[0]}→{v[1]}" for k, v in feedback["schedule_delta"].items()))
    for symbol, delta in list(feedback.get("build_deltas", {}).items())[:3]:
        lines.append(f"ptxas child minus parent {symbol[:60]} {delta}")
    a, b = feedback.get("parent_fingerprint"), feedback.get("fingerprint")
    if a and b:
        from harness.profile.memdiag import LABEL
        keys = ["time_us", "overfetch", "dram_pct", "occ", "regs", "waves", "long_sb", "l2_hit", "local_ld"]
        diffs = [f"{LABEL[k][0]} {a[k]:.3g}→{b[k]:.3g}" for k in keys
                 if a.get(k) is not None and b.get(k) is not None and abs(b[k] - a[k]) > 1e-6]
        if diffs:
            lines.append("候选 vs 冠军（同一用例的 ncu 指纹）：" + "，".join(diffs))
        return "\n".join(lines)
    for pair in feedback.get("launch_deltas", [])[:3]:
        relevant = {k: round(v, 3) for k, v in pair["delta"].items()
                    if any(term in k for term in DELTA_TERMS)}
        lines.append(f"child minus parent {pair['kernel'][:60]} {relevant}")
    return "\n".join(lines)
