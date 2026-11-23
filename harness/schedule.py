"""Versioned schedule embedded in a self-contained CUDA or CuTe source file.

A protocol describes one logical iteration of a reusable CTA-local buffer.
Ready orders transfer completion before reads. Reuse orders each reader's last
access before the next overwrite of the same slot. These are obligations on
the implementation, not a proof that arbitrary source implements the protocol.
"""
import json
import math
import re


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
        fields(step, "op reads result", path)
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


def validate(plan):
    fields(plan, "version algorithm tile block roles buffers edges", "schedule")
    require(type(plan["version"]) is int and plan["version"] == 1, "version", "expected 1")
    check_algorithm(plan["algorithm"])
    for key in ("tile", "block"):
        v = plan[key]
        require(isinstance(v, list) and len(v) == 3 and all(positive(i) for i in v), key, "three positive integer extents")
    block = plan["block"]
    threads = math.prod(block)
    require(threads <= 1024 and block[2] <= 64, "block", "exceeds CUDA thread-block limits")
    roles = plan["roles"]
    require(isinstance(roles, dict) and roles and all(name(k) and positive(n) for k, n in roles.items()),
            "roles", "expected named warp counts")
    require(sum(roles.values()) == (threads + 31) // 32, "roles", "must partition all CTA warps")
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
    return constants, shared_bytes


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
    constants, shared_bytes = validate(plan)
    generated = [f"constexpr int KH_{k} = {v};\n" if lang == "cuda" else f"KH_{k} = {v}\n"
                 for k, v in constants.items()]
    return "".join(lines[:params + 1] + generated + lines[end:]), {
        "plan": plan, "declared_shared_bytes": shared_bytes, "threads_per_cta": math.prod(plan["block"])}
