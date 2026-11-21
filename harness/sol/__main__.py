"""CLI：python -m harness.sol --problem gemm-relu [--from-json result.json] [--t-std-ms 1.23]

--from-json：platform_exec 的输出（单个 JSON 对象，或 JSONL 的最后一行），读取其中 cases。
--runtime "B=512, N=6144, M=1024=123.4"：也可手工给每用例耗时（us），可重复。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .calc import analyze, format_table
from .problems import REGISTRY, elementwise_generic
from .specs import SPECS


def _load_runtimes(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8").strip()
    obj = json.loads(text.splitlines()[-1]) if "\n" in text else json.loads(text)
    return {c["name"]: float(c["runtime_us"]) for c in obj.get("cases", [])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness.sol")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--problem", choices=sorted(REGISTRY))
    g.add_argument("--elementwise", help="逗号分隔的 MxN 列表，如 4096x4096,8192x8192")
    ap.add_argument("--n-in", type=int, default=1)
    ap.add_argument("--n-out", type=int, default=1)
    ap.add_argument("--dtype-bytes", type=int, default=4)
    ap.add_argument("--gpu", default="h20", choices=sorted(SPECS))
    ap.add_argument("--compute-dtype", default=None, help="fp32/tf32/bf16/fp16/fp8")
    ap.add_argument("--from-json", type=Path)
    ap.add_argument("--runtime", action="append", default=[], help="'用例名=耗时us'")
    ap.add_argument("--t-std-ms", type=float, help="题页显示的 Official baseline total (T_std)")
    ap.add_argument("--base", type=float, default=1000.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.problem:
        pdef = REGISTRY[a.problem]
    else:
        shapes = [tuple(int(x) for x in s.lower().split("x")) for s in a.elementwise.split(",")]
        pdef = elementwise_generic(shapes, a.dtype_bytes, a.n_in, a.n_out)

    runtimes = _load_runtimes(a.from_json) if a.from_json else {}
    for item in a.runtime:
        name, _, us = item.rpartition("=")
        runtimes[name] = float(us)

    res = analyze(pdef, SPECS[a.gpu], runtimes or None, a.compute_dtype, a.base,
                  t_std_us=a.t_std_ms * 1000 if a.t_std_ms else None)
    print(json.dumps(res, ensure_ascii=False, indent=1) if a.json else format_table(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
