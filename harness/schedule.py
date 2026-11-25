"""Versioned schedule embedded in a self-contained CUDA or CuTe source file.

A protocol describes one logical iteration of a reusable CTA-local buffer.
Ready orders transfer completion before reads. Reuse orders each reader's last
access before the next overwrite of the same slot. These are obligations on
the implementation, not a proof that arbitrary source implements the protocol.
"""
import json
import math
import re

from harness.pipeline import (PipelineError, SMEM_PER_CTA_MAX, SMEM_PER_SM, SMEM_RESERVED_PER_CTA, advisories,
                              bind, check_named_barriers, check_pipelines, generate, register_budget, role_layout)


class ScheduleError(ValueError):
    pass


def require(test, path, expected):
    if not test:
        raise ScheduleError(f"{path}: {expected}")


def fields(obj, names, path):
    require(isinstance(obj, dict) and set(obj) == set(names.split()), path, f"expected fields {names}")


def positive(n):
    return type(n) is int and 0 < n < 2**31


def name(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}", value)


def check_algorithm(algorithm):
    fields(algorithm, "family partition inputs steps outputs", "algorithm")
    for key in ("family", "partition"):
        value = algorithm[key]
        require(isinstance(value, str) and 0 < len(value.strip()) <= 240, f"algorithm.{key}", "expected a short description")
    inputs = algorithm["inputs"]
    require(isinstance(inputs, list) and inputs and all(name(v) for v in inputs)
            and len(set(inputs)) == len(inputs), "algorithm.inputs", "expected distinct input names")
    require(isinstance(algorithm["steps"], list) and algorithm["steps"], "algorithm.steps", "expected ordered dataflow")
    available = set(inputs)
    for i, step in enumerate(algorithm["steps"]):
        path = f"algorithm.steps[{i}]"
        fields(step, "op reads result intrinsic" if "intrinsic" in step else "op reads result", path)
        require(step["op"] in ("map", "contract", "reduce", "gather", "scatter", "scan", "transpose", "dispatch", "custom"),
                path + ".op", "unknown operation")
        reads, result = step["reads"], step["result"]
        require(isinstance(reads, list) and reads and all(name(v) and v in available for v in reads),
                path + ".reads", "use before definition or missing input")
        require(name(result) and result not in available, path + ".result", "expected a fresh result name")
        available.add(result)
    outputs = algorithm["outputs"]
    require(isinstance(outputs, list) and outputs and all(name(v) and v in available for v in outputs),
            "algorithm.outputs", "output must have a definition")


V2_OPTIONAL = {"pipelines", "named_barriers", "ctas_per_sm"}


def validate(plan):
    info = analyze(plan)
    return info["constants"], info["shared_bytes"]


def analyze(plan):
    """Validate a v1/v2 plan; return constants, shared bytes and v2 derived structure."""
    require(isinstance(plan, dict), "schedule", "expected an object")
    version = plan.get("version")
    require(type(version) is int and version in (1, 2), "version", "expected 1 or 2")
    base = set("version algorithm tile block roles buffers edges".split())
    require(base <= set(plan) <= (base | V2_OPTIONAL if version == 2 else base), "schedule",
            "expected fields " + " ".join(sorted(base)) + (" [+ " + " ".join(sorted(V2_OPTIONAL)) + "]" if version == 2 else ""))
    check_algorithm(plan["algorithm"])
    for key in ("tile", "block"):
        v = plan[key]
        require(isinstance(v, list) and len(v) == 3 and all(positive(i) for i in v), key, "three positive integer extents")
    block = plan["block"]
    threads = math.prod(block)
    require(threads <= 1024 and block[2] <= 64, "block", "exceeds CUDA thread-block limits")
    try:
        layout = role_layout(plan["roles"], version)
    except PipelineError as exc:
        raise ScheduleError(str(exc)) from exc
    roles = {k: r["warps"] for k, r in layout.items()}
    require(sum(roles.values()) == (threads + 31) // 32, "roles", "must partition all CTA warps")
    ctas = plan.get("ctas_per_sm", 1)
    require(positive(ctas) and ctas * threads <= 2048, "ctas_per_sm", "expected resident CTAs per SM within 2048 threads")
    buffers = plan["buffers"]
    require(isinstance(buffers, dict) and all(name(k) for k in buffers), "buffers", "expected named shared buffers")
    require(len({k.upper() for k in buffers}) == len(buffers), "buffers", "lowered constant names collide")
    required_edges = set()
    constants = dict(zip(("TILE_M", "TILE_N", "TILE_K"), plan["tile"]))
    constants.update(zip(("BLOCK_X", "BLOCK_Y", "BLOCK_Z"), block))
    shared_bytes = 0
    for key, buf in buffers.items():
        path = f"buffers.{key}"
        require(isinstance(buf, dict), path, "expected a buffer")
        keys = "slots bytes_per_slot copy writer readers"
        fields(buf, keys if buf.get("copy") == "sync" else keys + " completion", path)
        require(positive(buf["slots"]) and positive(buf["bytes_per_slot"]), path, "positive slot count and size required")
        require(buf["copy"] in ("sync", "cp_async", "tma"), path + ".copy", "unsupported transfer")
        if buf["copy"] != "sync":
            completion = buf["completion"]
            # Describe the completion event that establishes the ready edge, separately
            # from the consumer release required before reusing this physical slot.
            if buf["copy"] == "tma" or (isinstance(completion, dict) and completion.get("kind") == "mbarrier_tx"):
                fields(completion, "kind barrier phase expected_tx_bytes", path + ".completion")
                require(completion["kind"] == "mbarrier_tx" and name(completion["barrier"])
                        and completion["phase"] == "slot_epoch" and positive(completion["expected_tx_bytes"]),
                        path + ".completion", "expected a per-slot phase and positive transaction byte count")
            else:
                fields(completion, "kind pending_groups", path + ".completion")
                pending = completion["pending_groups"]
                require(completion["kind"] == "wait_group" and type(pending) is int and 0 <= pending < buf["slots"],
                        path + ".completion", "wait_group must cover the slot before consumption")
        writer, readers = buf["writer"], buf["readers"]
        require(name(writer) and writer in roles, path + ".writer", "unknown role")
        require(isinstance(readers, list) and readers and all(name(r) and r in roles for r in readers)
                and len(readers) == len(set(readers)), path + ".readers", "expected distinct declared roles")
        for reader in readers:
            required_edges.update(((key, "ready", writer, reader), (key, "reuse", reader, writer)))
        constants["SLOTS_" + key.upper()] = buf["slots"]
        constants["BYTES_" + key.upper()] = buf["bytes_per_slot"]
        shared_bytes += buf["slots"] * buf["bytes_per_slot"]
    require(isinstance(plan["edges"], list), "edges", "expected a list")
    for i, edge in enumerate(plan["edges"]):
        path = f"edges[{i}]"
        fields(edge, "buffer kind src dst scope", path)
        require(all(isinstance(x, str) for x in edge.values()), path, "expected string fields")
        buf, kind, src, dst = (edge[k] for k in ("buffer", "kind", "src", "dst"))
        identity = (buf, kind, src, dst)
        require(identity in required_edges, path, "unexpected, reversed or duplicate dependency")
        require(edge["scope"] in ("warp", "cta"), path + ".scope", "expected warp or cta")
        if edge["scope"] == "warp":
            require(src == dst and roles[src] == 1, path + ".scope", "warp scope cannot order these participants")
        required_edges.remove(identity)
    if required_edges:
        raise ScheduleError("edges: missing " + ", ".join("/".join(e) for e in sorted(required_edges)))
    try:
        baseline, reg_total = register_budget(layout, threads, ctas)
        pipes = check_pipelines(plan, layout)
        bars = check_named_barriers(plan, layout)
    except PipelineError as exc:
        raise ScheduleError(str(exc)) from exc
    pipeline_bytes = sum(p["dynamic_smem_bytes"] for p in pipes.values())
    total = shared_bytes + pipeline_bytes
    require(total <= SMEM_PER_CTA_MAX, "shared memory", f"declared {total} B exceeds the {SMEM_PER_CTA_MAX} B per-CTA limit")
    require(ctas * (total + SMEM_RESERVED_PER_CTA) <= SMEM_PER_SM, "ctas_per_sm",
            f"{ctas} CTA(s) x ({total} + {SMEM_RESERVED_PER_CTA}) B exceeds {SMEM_PER_SM} B per SM")
    for key, p in pipes.items():
        constants[f"STAGES_{key.upper()}"] = p["stages"]
        constants[f"SMEM_{key.upper()}"] = p["dynamic_smem_bytes"]
    return dict(constants=constants, shared_bytes=shared_bytes, total_shared_bytes=total, layout=layout,
                pipelines=pipes, named_barriers=bars, reg_baseline=baseline, reg_total=reg_total,
                ctas_per_sm=ctas, advisories=advisories(pipes, ctas), roles=roles)


def lower(source, lang, *, required=False):
    prefix = "//" if lang == "cuda" else "#"
    lines = source.splitlines(keepends=True)
    tags = [prefix + " @" + t for t in ("schedule", "parameters", "end-schedule")]
    marks = [[i for i, line in enumerate(lines) if line.strip() == tag] for tag in tags]
    if not any(marks) and not required:
        return source, None
    require(all(len(m) == 1 for m in marks), "schedule", "expected one @schedule, @parameters and @end-schedule")
    start, params, end = (m[0] for m in marks)
    require(start < params < end, "schedule", "markers out of order")
    encoded = []
    for line in lines[start + 1:params]:
        require(line.lstrip().startswith(prefix), "schedule", "expected commented JSON")
        encoded.append(line.lstrip()[len(prefix):])
    def unique_fields(pairs):
        obj = {}
        for key, value in pairs:
            require(key not in obj, key, "duplicate schedule field")
            obj[key] = value
        return obj

    try:
        plan = json.loads("".join(encoded), object_pairs_hook=unique_fields)
    except (ValueError, RecursionError) as e:
        raise ScheduleError(f"schedule JSON: {e}") from e
    info = analyze(plan)
    constants, shared_bytes = info["constants"], info["shared_bytes"]
    unused = "[[maybe_unused]] " if plan["version"] == 2 else ""
    generated = [f"{unused}constexpr int KH_{k} = {v};\n" if lang == "cuda" else f"KH_{k} = {v}\n"
                 for k, v in constants.items()]
    v2_managed = plan["version"] == 2 and (info["pipelines"] or info["named_barriers"] or info["reg_total"])
    require(lang == "cuda" or not v2_managed, "schedule", "pipelines, named barriers and regs lower to CUDA only")
    if lang == "cuda" and plan["version"] == 2:
        generated += generate(plan, info["layout"], info["pipelines"], info["named_barriers"], info["reg_baseline"],
                              math.prod(plan["block"]))
        if v2_managed:
            try:
                bind("".join(lines[end + 1:]), info["layout"], info["pipelines"], info["named_barriers"])
            except PipelineError as exc:
                raise ScheduleError(str(exc)) from exc
    if lang == "cuda":
        definitions = {
            "fma_rn": ("contract", 2, "(x,y,acc)", "__fmaf_rn((x),(y),(acc))"),
            "add_rn": ("map", 2, "(x,y)", "__fadd_rn((x),(y))"),
            "mul_rn": ("map", 2, "(x,y)", "__fmul_rn((x),(y))"),
            "relu": ("map", 1, "(x)", "fmaxf((x),0.f)"),
        }
        for step in plan["algorithm"]["steps"]:
            if "intrinsic" not in step:
                continue
            spec = definitions.get(step["intrinsic"]) if isinstance(step["intrinsic"], str) else None
            require(spec and step["op"] == spec[0] and len(step["reads"]) == spec[1],
                    step["result"], "intrinsic incompatible with operation or operand count")
            generated.append(f"#define KH_OP_{step['result']}{spec[2]} {spec[3]}\n")
        from .tma import lower_tma
        try:
            generated.extend(lower_tma(plan, "".join(lines[end + 1:])))
        except ValueError as exc:
            raise ScheduleError(str(exc)) from exc
    if lang == "cuda" and "// @cta-cycle " in source:
        body = "".join(lines[end + 1:])
        declarations = re.findall(r"(?m)^\s*// @cta-cycle (\w+) (\w+)\s*$", body)
        declared = {key for key, _ in declarations}
        require(declared == set(plan["buffers"]), "cta-cycle", "bind each shared buffer to a source array")
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", body, flags=re.S)
        for key, array in declarations:
            require(plan["buffers"][key]["copy"] == "sync" and
                    all(e["scope"] == "cta" for e in plan["edges"] if e["buffer"] == key),
                    key, "cta-cycle requires synchronous CTA copies")
            accesses = list(re.finditer(r"\b" + re.escape(array) + r"(?:\s*\[[^;\n]*?\])+\s*(=)?", code))
            writes = [m for m in accesses if m[1]]
            reads = [m for m in accesses if not m[1] and writes and m.start() > writes[-1].end()]
            require(writes and reads, key, "expected shared-array store and load")
            ready = code[writes[-1].end():reads[0].start()]
            release = code[reads[-1].end():]
            require(re.search(r"(?m)^\s*KH_READY\(\);", ready), key, "missing ready before first shared read")
            require(re.match(r"[^}]*}\s*KH_REUSE\(\);", release, re.S), key, "missing reuse after last reader")
        generated.extend(["#define KH_READY() __syncthreads()\n", "#define KH_REUSE() __syncthreads()\n"])
    meta = {"plan": plan, "declared_shared_bytes": shared_bytes, "threads_per_cta": math.prod(plan["block"])}
    if plan["version"] == 2:
        meta.update(total_shared_bytes=info["total_shared_bytes"], ctas_per_sm=info["ctas_per_sm"],
                    roles={k: {x: r[x] for x in ("warp0", "warps", "regs")} for k, r in info["layout"].items()},
                    reg_baseline=info["reg_baseline"], reg_total=info["reg_total"],
                    pipelines={k: {x: p[x] for x in ("stages", "producer", "consumer", "copy", "bytes_per_stage",
                                                     "dynamic_smem_bytes")} for k, p in info["pipelines"].items()},
                    named_barriers=info["named_barriers"], advisories=info["advisories"])
    return "".join(lines[:params + 1] + generated + lines[end:]), meta


def residency(meta):
    """Static upper bounds on resident CTAs per SM implied by a lowered schedule (no register term)."""
    threads = meta["threads_per_cta"]
    smem = meta.get("total_shared_bytes", meta["declared_shared_bytes"])
    by_smem = SMEM_PER_SM // (smem + SMEM_RESERVED_PER_CTA) if smem else 32
    return {"smem_bytes": smem, "ctas_by_smem": by_smem, "ctas_by_threads": 2048 // threads,
            "ctas_bound": min(32, by_smem, 2048 // threads)}


def schedule_delta(parent, child):
    """Changed schedule facts, parent -> child, as {field: [before, after]}. Works without a GPU."""
    out = {}
    if not parent or not child:
        return out
    a, b = residency(parent), residency(child)
    for key in ("smem_bytes", "ctas_by_smem", "ctas_by_threads", "ctas_bound"):
        if a[key] != b[key]:
            out[key] = [a[key], b[key]]
    if parent["threads_per_cta"] != child["threads_per_cta"]:
        out["threads_per_cta"] = [parent["threads_per_cta"], child["threads_per_cta"]]
    for key in ("tile", "block"):
        if parent["plan"][key] != child["plan"][key]:
            out[key] = [parent["plan"][key], child["plan"][key]]
    pa, pb = parent.get("pipelines", {}), child.get("pipelines", {})
    for name in sorted(pa.keys() | pb.keys()):
        x, y = pa.get(name, {}), pb.get(name, {})
        for key in ("stages", "bytes_per_stage", "copy"):
            if x.get(key) != y.get(key):
                out[f"pipeline.{name}.{key}"] = [x.get(key), y.get(key)]
    ra, rb = parent.get("roles"), child.get("roles")
    if ra != rb and (ra or rb):
        out["roles"] = [ra, rb]
    sa = [x["suggested_min_stages"] for x in parent.get("advisories", [])]
    sb = [x["suggested_min_stages"] for x in child.get("advisories", [])]
    if sa != sb:
        out["latency_advisories"] = [sa, sb]
    return out
