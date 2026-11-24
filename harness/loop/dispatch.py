"""Fit one dimension threshold on measured GEMM variants and emit a self-contained CUDA candidate."""
import hashlib
import itertools
import re
import time
from . import driver
from harness.sol.problems import GEMM_RELU, match_case


def fit(variants):
    best = None
    for left, right in itertools.permutations(variants, 2):
        for axis in ("B", "N", "M"):
            for threshold in sorted({c.dims[axis] for c in GEMM_RELU.cases})[:-1]:
                cost = sum((left if c.dims[axis] <= threshold else right)[1][c.name] for c in GEMM_RELU.cases)
                if cost < min(sum(left[1].values()), sum(right[1].values())) and (best is None or cost < best[0]):
                    best = cost, axis, threshold, left[0], right[0]
    return best


def compose(paths, axis, threshold, incumbent):
    # The dispatcher owns no shared storage. Each child was lowered before embedding.
    import json
    from harness.schedule import lower
    _, metadata = lower(incumbent.read_text(), "cuda", required=True)
    # The wrapper owns no shared storage or roles of its own: drop v2 resources, keep plain warp counts.
    plan = {k: v for k, v in metadata["plan"].items() if k not in ("pipelines", "named_barriers", "ctas_per_sm")}
    plan.update(version=1, buffers={}, edges=[], roles={k: r if type(r) is int else r.get("warps", 4 * r.get("warpgroups", 0))
                                             for k, r in plan["roles"].items()})
    algo = plan["algorithm"]
    plan["algorithm"] = dict(algo, family="shape-dispatch", partition=f"{axis} <= {threshold}",
                             steps=[dict(op="dispatch", reads=algo["inputs"], result="selected")], outputs=["selected"])
    prefix = "// @schedule\n// " + json.dumps(plan) + "\n// @parameters\n// @end-schedule\n"
    headers, functions = [], []
    for i, path in enumerate(paths):
        source = path.read_text()
        if "// @dispatch " in source or len(re.findall(r'extern\s+"C"', source)) != 1:
            raise ValueError("unsupported dispatcher input")
        source = re.sub(r"(?m)^// @(schedule|parameters|end-schedule|cta-cycle)[^\n]*$", "", source)
        includes = re.findall(r"(?m)^\s*(#include\s*[<\"][^>\"]+[>\"])\s*$", source)
        headers.extend(includes)
        for line in includes:
            source = source.replace(line, "")
        source = source.replace('extern "C"','')
        macros = re.findall(r"(?m)^#define\s+(\w+)", source)
        functions.append(f"namespace variant{i} {{\n{source}\n}}\n" + "".join(f"#undef {m}\n" for m in macros))
    wrapper = f"""
// @dispatch {axis} {threshold}
extern "C" void solution(const float* a,const float* w,const float* b,float* c,size_t B,size_t N,size_t M) {{
    if ({axis} <= {threshold}) variant0::solution(a,w,b,c,B,N,M);
    else variant1::solution(a,w,b,c,B,N,M);
}}
"""
    return lower(prefix + "\n".join(dict.fromkeys(headers)) + "\n" + "\n".join(functions) + wrapper, "cuda")[0]


def proposal(cfg, state):
    if cfg.slug != "gemm-relu" or cfg.lang != "cuda":
        return None
    archive = driver.REPO / "archive/candidates" / cfg.slug
    variants = {}
    for row in state.recent:
        if str(row.get("status")).upper() != "ACCEPTED":
            continue
        cases = {}
        for item in row.get("local_cases", []):
            case = match_case(GEMM_RELU, item["name"])
            if case:
                cases[case.name] = item["median_us"]
        path = archive / (row["ts"] + ".cu")
        if len(cases) == len(GEMM_RELU.cases) and path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == row["candidate_sha"]:
            variants[row["candidate_sha"]] = (path, cases)
    choice = fit(list(variants.values()))
    if not choice:
        return None
    cost, axis, threshold, left, right = choice
    ts = str(time.time_ns())
    candidate = archive / (ts + ".cu")
    try:
        source = compose([left, right], axis, threshold, left)
    except ValueError:
        return None
    candidate.write_text(source)
    return ts, candidate, left, 0, dict(change_class="shape-dispatch", hypothesis=f"{axis} <= {threshold}",
        from_insight=f"measured variants {left.stem}, {right.stem}", predicted_total_us=str(cost))
