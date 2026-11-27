"""参考实现的“目录”：每个可复制的参考文件里有哪些 kernel / 函数、在第几行。

纯脚本、零 token。agent 拿到目录后用 `sed -n 'a,bp' 文件` 只读需要的那几十到几百行，
而不是把 50–115 KB 的整个文件读进上下文（PyTorch SoftMax.cu 约 91 KB ≈ 2.5 万 token）。
"""
from __future__ import annotations

import re
from pathlib import Path

CUDA_DEF = re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(?:__global__|__device__|__host__|static|inline|void|int|float|"
                      r"auto|bool|size_t)[^;{]*?\b([A-Za-z_]\w*)\s*\([^;]*$")
PY_DEF = re.compile(r"^\s*(?:@cute\.\w+\s*)?(?:class|def)\s+([A-Za-z_]\w*)")
SKIP = {"if", "for", "while", "switch", "return", "sizeof", "static_assert", "defined"}


def entries(path: Path) -> list[tuple[int, int, str, str]]:
    """(起始行, 结束行, 名字, 首行摘要)。结束行取下一个条目的前一行，粗略但够定位。"""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return []
    pattern = PY_DEF if path.suffix == ".py" else CUDA_DEF
    found = []
    for number, line in enumerate(lines, 1):
        m = pattern.match(line)
        if m and m[1] not in SKIP:
            found.append((number, m[1], line.strip()[:110]))
    out = []
    for i, (start, name, head) in enumerate(found):
        end = (found[i + 1][0] - 1) if i + 1 < len(found) else len(lines)
        out.append((start, end, name, head))
    return out


def build(repo_root: Path, slug: str, tried: set[str] = frozenset(), limit_chars: int = 5000) -> str:
    from harness import refs
    blocks = []
    for row in refs.load(slug):
        if not str(row.get("status", "")).startswith("ok") or str(row.get("license", "NONE")).upper() == "NONE":
            continue
        base = refs.local_dir(row["repo"])
        files = [base / p for p in row.get("paths", []) if (base / p).is_file() and Path(p).name != "LICENSE"]
        if not files:
            continue
        mark = "（已移植过）" if row["repo"] in tried else "（还没移植过）"
        blocks.append(f"- {row['repo']} [{row.get('role')}, {row.get('license')}] {mark}")
        for f in files:
            items = entries(f)
            kernels = [e for e in items if "__global__" in e[3] or f.suffix == ".py"]
            shown = (kernels or items)[:12]
            rel = f.relative_to(repo_root)
            blocks.append(f"  {rel}（{f.stat().st_size // 1000} KB，{len(items)} 个函数）")
            blocks.extend(f"    {s}-{e}: {head}" for s, e, _, head in shown)
    text = "\n".join(blocks)
    return text[:limit_chars] + ("\n  …（目录截断）" if len(text) > limit_chars else "")
