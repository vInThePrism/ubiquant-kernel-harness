"""题目公式登记表：每个用例的 FLOPs 与最少搬运字节。

最少字节 = 每个输入读一次 + 每个输出写一次（假设完美复用，不计中间量）。
用例名与平台 Submit 详情页 "Benchmark results" 中的名字对应（见 case_key）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Case:
    name: str           # 平台显示的用例名
    dims: dict          # 维度
    flops: float
    min_bytes: float


@dataclass(frozen=True)
class ProblemDef:
    slug: str
    title: str
    compute_dtype: str          # 默认用于计算峰值的精度
    cases: tuple[Case, ...]
    note: str = ""


def _elementwise(slug: str, title: str, shapes, dtype_bytes=4, flops_per_elem=1.0, n_in=1, n_out=1, note=""):
    cases = []
    for m, n in shapes:
        e = m * n
        cases.append(Case(f"{m}x{n}", {"M": m, "N": n}, flops_per_elem * e, (n_in + n_out) * e * dtype_bytes))
    return ProblemDef(slug, title, "fp32", tuple(cases), note)


_ACT_SHAPES = [(4096, 4096), (6144, 4096), (4096, 7168), (4096, 8192), (8192, 8192)]

GELU = _elementwise("gelu", "GELU", _ACT_SHAPES, flops_per_elem=8,
                    note="逐元素，带宽受限；FLOPs 为粗估，不影响结论")
HARD_SIGMOID = _elementwise("hard-sigmoid", "Hard Sigmoid", _ACT_SHAPES, flops_per_elem=1)


def _gemm_relu():
    # tensara/problems gemm-relu：C[B,M] = relu(A[B,N] @ W[M,N]^T + b[M])，fp32
    cfgs = [(512, 6144, 1024), (512, 8192, 1024), (512, 8192, 2048),
            (1024, 2048, 2048), (1024, 4096, 2048), (1024, 4096, 4096)]
    cases = []
    for B, N, M in cfgs:
        flops = 2.0 * B * N * M + 2.0 * B * M          # 乘加 + bias + relu
        nbytes = 4.0 * (B * N + M * N + M + B * M)
        cases.append(Case(f"B={B}, N={N}, M={M}", {"B": B, "N": N, "M": M}, flops, nbytes))
    return ProblemDef("gemm-relu", "GEMM with Bias and ReLU", "fp32", tuple(cases),
                      note="fp32 输入；若容差允许 TF32，可用 --compute-dtype tf32 看上限")


GEMM_RELU = _gemm_relu()

REGISTRY: dict[str, ProblemDef] = {p.slug: p for p in (GELU, HARD_SIGMOID, GEMM_RELU)}


def elementwise_generic(shapes, dtype_bytes=4, n_in=1, n_out=1, flops_per_elem=1.0) -> ProblemDef:
    """未登记的逐元素题：python -m harness.sol --elementwise 4096x4096,8192x8192 ..."""
    return _elementwise("elementwise", "elementwise", shapes, dtype_bytes, flops_per_elem, n_in, n_out)


def case_key(name: str) -> str:
    """规范化用例名：去空白、小写，便于平台名与登记名匹配。"""
    return re.sub(r"\s+", "", name).lower()


def match_case(pdef: ProblemDef, name: str) -> Case | None:
    k = case_key(name)
    for c in pdef.cases:
        if case_key(c.name) == k:
            return c
    return None
