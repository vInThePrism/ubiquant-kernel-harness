"""ForgeKernel's reference-first workflow, run on this repo's loop (vendor/forgekernel, Apache-2.0).

Reused unmodified from upstream (imported, not copied into harness/):
  * forgekernel.milestone  — milestone schema validation, decision DAG, gates, target_ms
  * forgekernel.resume     — prefix-reuse invalidation when the teacher patches a milestone
  * forgekernel/loop/kb_lint.py — leak lint for knowledge-base entries
  * meta/*.md, meta_milestone.md, docs/milestones-template.md — teacher prompts and policy
  * hw_kb/cutedsl/sm90, kernels/**/h100 — mechanism KB and reference kernels
Adapted here: prompt bindings for this repo (prompts.py), milestone progress and the M0 freeze
(state.py), teacher sessions (teacher.py), KB retrieval (kb.py). See docs/FORGE.md.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
VENDOR = REPO / "vendor" / "forgekernel"
if str(VENDOR / "src") not in sys.path:
    sys.path.insert(0, str(VENDOR / "src"))

from forgekernel.milestone import (gate_blocks, is_valid, parse_milestone_dag,  # noqa: E402,F401
                                   parse_target_ms, validate_milestone)
from forgekernel.resume import compute_reopen, compute_resume  # noqa: E402,F401


def _load_kb_lint():
    # forgekernel.loop/__init__ imports the 12k-line upstream driver; load the lint module alone.
    spec = importlib.util.spec_from_file_location("forgekernel_kb_lint", VENDOR / "src/forgekernel/loop/kb_lint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kb_lint = _load_kb_lint()
