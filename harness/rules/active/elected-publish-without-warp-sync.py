"""One elected lane publishes that a shared resource is free/ready (frees a KV page, bumps a
counter, flips a flag) while other lanes of its warp may still be using it. Lanes of a warp are
not guaranteed to run in lockstep on Volta+, so the election must follow __syncwarp()."""
import re

from harness.rules import api

RULE = {"id": "elected-publish-without-warp-sync", "lang": "cuda", "severity": "warning",
        "summary": "lane-0 publish (atomic / release store / fence) without a preceding __syncwarp in the same iteration",
        "origin": "seed: page-free published by lane 0 before sibling lanes finished (course example)"}

ELECTED = (r"(kh_lane_id\s*\(\s*\)|\blane(_?id)?\b|\blaneid\b|threadIdx\.x\s*%\s*32|threadIdx\.x\s*&\s*(31|0x1f))"
           r"\s*\)?\s*==\s*0|\belect_one\b|elect\.sync")
PUBLISH = (r"\batomic(Exch|Add|Sub|CAS|Or|And|Xor|Inc|Dec|Max|Min)\w*\s*\(|st(\.\w+)*\.release|red(\.\w+)*\.release|"
           r"atom(\.\w+)*\.release|__threadfence\w*\s*\(|memory_order_release|\.store\s*\(")
SYNC = r"\b__syncwarp\s*\(|\b__syncthreads\s*\(|KH_NBAR_\w+_SYNC|\bbar\.sync\b|\.sync\s*\(\s*\)|\bconsumer_release\s*\("


def check(ctx):
    code, out = ctx.code, []
    for blk in api.if_blocks(code, ELECTED, start=ctx.body_start):
        m = re.search(PUBLISH, code[blk.open:blk.close + 1])
        if not m:
            continue
        if re.search(SYNC, api.preceding_in_iteration(code, blk.start)):
            continue
        out.append((blk.open + m.start(),
                    f"lane-elected publish ('{m.group(0).strip()}') under '{blk.header.strip()[:50]}' with no __syncwarp() "
                    "earlier in this iteration: sibling lanes may still read/write the resource being released."))
    return out
