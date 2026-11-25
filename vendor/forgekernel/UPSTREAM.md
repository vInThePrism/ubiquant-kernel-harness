# vendor/forgekernel — upstream provenance

- Upstream: https://github.com/OpenBMB/ForgeKernel
- Commit: b2c8ae8510e02c28576808910a6b8827721ab7dc (2026-11-11), read 2026-11-25
- License: Apache License 2.0 (`LICENSE`, `NOTICE` kept as shipped)
- Paper: ForgeKernel: Self-Evolving Kernels Catching and Surpassing Experts and Agents, arXiv:2611.04998

**Every file in this directory is a verbatim copy of the upstream file at that commit; none is
modified.** This repo's adaptations live outside it (`harness/forge/`, `conftest.py` path setup).

Copied:
- `src/forgekernel/__init__.py`, `src/forgekernel/milestone.py`, `src/forgekernel/resume/` — imported by `harness.forge`
- `src/forgekernel/loop/kb_lint.py` — loaded by file path (the upstream `loop/__init__.py` pulls in the full driver)
- `meta/` (all teacher/student prompts), `meta_milestone.md`, `docs/milestones-template.md`, `docs/design/milestone-distillation.md`
- `hw_kb/README.md`, `hw_kb/cutedsl/{README,TEMPLATE}.md`, `hw_kb/cutedsl/sm90/` (55 entries), `hw_kb/cuda/{README,TEMPLATE}.md`
- `kernels/README*.md` and every `kernels/**/h100/` kernel (CuTe DSL; reference kernels for distillation)
- `tests/test_milestone.py`, `tests/test_resume_invalidation.py` — upstream tests, run by this repo's pytest

Not copied: the upstream loop driver, task/run system, GPU job tooling, B200 trees.

Contest note: kernels derived from these references must record the source in
`problems/<slug>/notes.md` (contest rule on reusing third-party code; Apache-2.0 attribution).
