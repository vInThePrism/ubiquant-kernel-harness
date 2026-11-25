"""无人值守时自动蒸馏 ForgeKernel 里程碑（docs/FORGE.md）。

顺序：problem.toml 的 oracle → harness/forge/oracles.toml → 停滞后用本仓库最新参考代际（至少比种子多一代）。
同一参考只尝试一次（记在 problems/<slug>/scratch/distill_attempts.json），失败不影响搜索继续。
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

from .driver import REPO


def _spec(cfg, st, plateau: int) -> str | None:
    if cfg.oracle:
        return ",".join(cfg.oracle)
    table = tomllib.loads((REPO / "harness/forge/oracles.toml").read_text()).get(cfg.slug, {})
    if table.get("oracle"):
        return ",".join(table["oracle"])
    from harness.promote import chain
    gens = chain(REPO, cfg.slug)
    if len(gens) >= 2 and st.no_gain_rounds >= plateau:
        return f"reference@{gens[-1]['kernel']}"
    return None


def maybe_distill(cfg, teacher: str, st, plateau: int, timeout_s: int) -> dict | None:
    from harness.forge import state as fs
    if fs.milestone_text(cfg.slug):
        return None
    spec = _spec(cfg, st, plateau)
    if not spec:
        return None
    marker = cfg.dir / "scratch" / "distill_attempts.json"
    tried = json.loads(marker.read_text()) if marker.is_file() else []
    if spec in tried:
        return None
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(tried + [spec]))
    from harness.forge.teacher import distill
    try:
        out = distill(cfg, teacher, "reference" if spec.startswith("reference@") else spec, timeout_s=timeout_s)
    except (OSError, ValueError, KeyError) as exc:
        return {"spec": spec, "ok": False, "error": str(exc)[:300]}
    return {"spec": spec, **{k: out.get(k) for k in ("ok", "rc", "attempt", "violations")}}
