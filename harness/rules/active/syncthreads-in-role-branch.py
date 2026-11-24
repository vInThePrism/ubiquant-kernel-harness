"""A CTA-wide barrier inside a branch that only some warps take never completes (or completes
with the wrong participants). Warp-specialized kernels hit this when a refactor moves
__syncthreads() or a pipeline init into one role's branch."""
import re

from harness.rules import api

RULE = {"id": "syncthreads-in-role-branch", "lang": "cuda", "severity": "error",
        "summary": "__syncthreads()/pipeline init inside a branch taken by only some warps",
        "origin": "seed: docs/SCHEDULE_V2.md (warp specialization)"}

PARTIAL = r"kh_role_\w+\s*\(\s*\)|kh_warp_id\s*\(\s*\)\s*[<>=!]|\bwarp_?id\w*\s*[<>=!]|kh_lane_id\s*\(\s*\)\s*[<>=!]|\blane(_?id)?\s*[<>=!]"


def check(ctx):
    code, out = ctx.code, []
    inits = "|".join(re.escape(n) for n in api.pipeline_aliases(code)) or "(?!x)x"
    barrier = rf"\b__syncthreads\s*\(|\b(?:{inits})::init\s*\("
    for blk in api.if_blocks(code, PARTIAL, start=ctx.body_start):
        for part in [blk, *blk.else_blocks]:
            for m in re.finditer(barrier, code[part.open:part.close + 1]):
                out.append((part.open + m.start(),
                            f"CTA-wide barrier inside a branch on '{blk.header.strip()[:60]}'; warps outside it never arrive. "
                            "Hoist it before the role split or use a named barrier (KH_NBAR_*) over the participating roles."))
    return out
