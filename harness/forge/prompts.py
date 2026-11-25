"""Render ForgeKernel's upstream teacher prompts for this repo: same text, this repo's bindings.

The upstream files are read from vendor/forgekernel/meta/ and filled with `str.replace`, exactly as
upstream's `render_prompt` does. Every `{TOKEN}` a prompt uses must be bound; inputs this repo does
not have are bound to an explicit "not provided" note so the teacher skips those sections instead
of waiting for them.
"""
from __future__ import annotations

from pathlib import Path
import re

from . import REPO, VENDOR

ADAPTER = Path(__file__).with_name("adapter.md")
NOT_PROVIDED = "（本仓库不提供：{what}。跳过依赖它的段落。）"

PROMPTS = {
    # role: (cuda prompt, cutedsl prompt)
    "distill": ("meta/cuda/distill_prompt.md", "meta/distill_prompt.md"),
    "diagnose": ("meta/diagnose_prompt.md", "meta/diagnose_prompt.md"),
    "patch": ("meta/cuda/patch_prompt.md", "meta/patch_prompt.md"),
    "m0_audit": ("meta/m0_audit_prompt.md", "meta/m0_audit_prompt.md"),
}

ABSENT = {
    "REF_BASELINE": "库基线的逐 kernel NCU 档案（forge baseline）",
    "WINDOW_CONTRACT": "计时窗口契约（window.toml）；本赛计时口径见 docs/ARCHITECTURE.md C3：预热后同 shape 串行 100 次取中位数，端到端",
    "GATE_WINDOW": "gate 计时窗口注解；gate 的时间一律指端到端总时间",
    "CANDIDATES_PATH": "no candidates file",
    "VERDICT_PROBE_BRIEF": "verdict probe 通道",
    "VERDICT_PROBE_BRIEF_AUDIT": "verdict probe 通道",
}


def template_path(role: str, lang: str) -> Path:
    cuda, dsl = PROMPTS[role]
    return VENDOR / (dsl if lang == "cute" else cuda)


def tokens_in(text: str) -> set[str]:
    return set(re.findall(r"\{([A-Z_]+)\}", text))


def bindings(cfg, *, oracle: list[Path], milestone: Path, trajectory: Path | None = None,
             meta_trajectory: Path | None = None, diagnosis: Path | None = None, arch_ref: str | None = None) -> dict:
    rel = lambda p: str(p.relative_to(REPO)) if p and p.is_absolute() and p.is_relative_to(REPO) else str(p)  # noqa: E731
    b = {
        "LANGUAGE": "cutedsl" if cfg.lang == "cute" else "cuda (single file, no CUTLASS headers)",
        "MILESTONES_TEMPLATE_PATH": rel(VENDOR / "docs/milestones-template.md"),
        "META_MILESTONE_PATH": rel(VENDOR / "meta_milestone.md"),
        "MILESTONE_PATH": rel(milestone),
        "ORACLE": ", ".join(rel(p) for p in oracle) if oracle else NOT_PROVIDED.format(what="参考源码"),
        "KB_READ_DIR": rel(VENDOR / "hw_kb/cutedsl/sm90") + "（另见 docs/knowledge/）",
        "KB_ARCH": "sm90",
        "ARCH_REF": arch_ref or NOT_PROVIDED.format(what="参考 kernel 在 H20 上的实测时间；target_ms 先按 [ESTIMATE] 写，并注明依据"),
        "TRAJECTORY_PATH": rel(trajectory) if trajectory else NOT_PROVIDED.format(what="学生轨迹（尚无）"),
        "META_TRAJECTORY_PATH": rel(meta_trajectory) if meta_trajectory else NOT_PROVIDED.format(what="teacher 历史（尚无）"),
        "DIAGNOSIS_PATH": rel(diagnosis) if diagnosis else NOT_PROVIDED.format(what="诊断结果"),
    }
    for token, what in ABSENT.items():
        b[token] = what if token == "CANDIDATES_PATH" else NOT_PROVIDED.format(what=what)
    return {f"{{{k}}}": v for k, v in b.items()}


def render(role: str, cfg, binds: dict, output_note: str) -> str:
    """Adapter preamble + the upstream prompt with every token bound + where to write."""
    text = template_path(role, cfg.lang).read_text(encoding="utf-8")
    missing = {t for t in tokens_in(text) if f"{{{t}}}" not in binds}
    if missing:
        raise KeyError(f"unbound tokens in {role} prompt: {sorted(missing)}")
    for token, value in binds.items():
        text = text.replace(token, value)
    return ADAPTER.read_text(encoding="utf-8") + "\n---\n\n" + text + "\n\n## 本轮输出\n" + output_note + "\n"
