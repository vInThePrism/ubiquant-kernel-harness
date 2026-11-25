"""wgmma reads shared memory asynchronously. Releasing the pipeline slot right after issuing
wgmma lets the producer overwrite operands that the tensor core has not read yet."""
import re

from harness.rules import api

RULE = {"id": "consumer-release-before-wgmma-wait", "lang": "cuda", "severity": "warning",
        "summary": "pipeline consumer_release in a wgmma loop with no wgmma.wait_group before it",
        "origin": "seed: docs/SCHEDULE_V2.md (consumer_release contract)"}

WAIT = r"wgmma\.wait_group|warpgroup_wait\w*\s*[<(]|\bwgmma_wait\w*\s*[<(]"


def check(ctx):
    code = ctx.code
    if "wgmma.mma_async" not in code:
        return []
    names = "|".join(re.escape(n) for n in api.pipeline_aliases(code))
    if not names:
        return []
    out = []
    for m in re.finditer(rf"\b(?:{names})::consumer_release\s*\(", code[ctx.body_start:]):
        pos = ctx.body_start + m.start()
        if not re.search(WAIT, api.preceding_in_iteration(code, pos)):
            out.append((pos, "consumer_release with no wgmma.wait_group earlier in this iteration: the producer may "
                             "overwrite operands wgmma has not consumed. Wait for the group that read this stage first."))
    return out
