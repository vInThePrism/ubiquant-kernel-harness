"""强参考 kernel：每道题都从开源强实现出发，不让 agent 从零写。

流程（python -m harness.refs prepare --problem SLUG --agent A）：
1. scout：agent 读题面和 catalog.toml，挑出最匹配的参考；可以上网（WebSearch）找目录外的仓库。
   输出 problems/<slug>/refs.toml，每项是 repo + 文件路径 + role（seed/oracle/related/spec）+ 理由。
2. fetch：脚本用 git 稀疏检出这些文件到 vendor/refs/<owner>__<repo>/（gitignore），
   固定 commit 写回 refs.toml，读 LICENSE 判定许可证；无许可证的仓库降为只读（related/spec）。
3. 兜底：scout 失败或没有可用的 seed 时，按 catalog 的关键词匹配题面，自动选参考，保证一定有一个强 base。
4. 题目若在 tensara/problems 里（平台同源），自动加 spec 参考：签名、测试 shape、容差与平台一致。

被检出的代码只给 agent 读，harness 从不执行它。
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CATALOG = Path(__file__).with_name("catalog.toml")
VENDOR = REPO / "vendor" / "refs"
ROLES = ("seed", "oracle", "related", "spec")
PERMISSIVE = {"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "Unlicense", "Zlib"}


def refs_path(slug: str) -> Path:
    return REPO / "problems" / slug / "refs.toml"


def catalog() -> dict:
    return tomllib.loads(CATALOG.read_text())


# ---------- refs.toml 读写（不依赖第三方 TOML 写库） ----------

def load(slug: str) -> list[dict]:
    p = refs_path(slug)
    return tomllib.loads(p.read_text()).get("ref", []) if p.is_file() else []


def _q(v) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(_q(x) for x in v) + "]"
    return json.dumps(v, ensure_ascii=False)


def save(slug: str, refs: list[dict]) -> None:
    out = ["# 本题的强参考（harness.refs 生成；fetch 写入 commit 与 license）。", ""]
    for r in refs:
        out.append("[[ref]]")
        for k in ("repo", "role", "paths", "why", "commit", "license", "status"):
            if r.get(k) not in (None, "", []):
                out.append(f"{k} = {_q(r[k])}")
        out.append("")
    refs_path(slug).write_text("\n".join(out), encoding="utf-8")


# ---------- fetch ----------

def local_dir(repo: str) -> Path:
    return VENDOR / repo.replace("/", "__")


def detect_license(d: Path) -> str:
    for f in sorted(d.glob("*")):
        if not re.match(r"(?i)^(licen[cs]e|copying)", f.name) or not f.is_file():
            continue
        t = f.read_text(errors="ignore")[:4000]
        if "MIT License" in t or "Permission is hereby granted, free of charge" in t:
            return "MIT"
        if "Apache License" in t:
            return "Apache-2.0"
        if "Redistribution and use in source and binary forms" in t:
            return "BSD-3-Clause" if "Neither the name" in t or "contributors may be used" in t else "BSD-2-Clause"
        if "unlicense" in t.lower():
            return "Unlicense"
        return "OTHER"
    return "NONE"


def _git(*args, cwd=None, timeout=600) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout)


def fetch_one(ref: dict, slug: str) -> dict:
    """稀疏检出 ref 的文件。多道题并行准备时同一仓库串行（文件锁）。"""
    import fcntl
    VENDOR.mkdir(parents=True, exist_ok=True)
    with open(VENDOR / f".{ref['repo'].replace('/', '__')}.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        return _fetch_one(ref, slug)


def _fetch_one(ref: dict, slug: str) -> dict:
    repo = ref["repo"]
    paths = [p.replace("{slug}", slug) for p in ref.get("paths", [])]
    d = local_dir(repo)
    url = f"https://github.com/{repo}"
    try:
        stale = d / ".git" / "index.lock"
        if stale.exists():  # 持锁时还在的 index.lock 一定是之前中断的残留
            stale.unlink()
        if (d / ".git").is_dir() and _git("rev-parse", "HEAD", cwd=d).returncode:
            shutil.rmtree(d)  # 上次 clone 中途被打断
        if not (d / ".git").is_dir():
            d.parent.mkdir(parents=True, exist_ok=True)
            r = _git("clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(d))
            if r.returncode:
                return {**ref, "status": f"clone failed: {r.stderr.strip()[-200:]}"}
        if ref.get("commit"):
            have = _git("rev-parse", "HEAD", cwd=d).stdout.strip()
            if have != ref["commit"]:
                r = _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", ref["commit"], cwd=d)
                if r.returncode == 0:
                    _git("update-ref", "HEAD", ref["commit"], cwd=d)
        listed = set(_git("ls-tree", "-r", "--name-only", "HEAD", cwd=d).stdout.split())
        top = set(_git("ls-tree", "--name-only", "HEAD", cwd=d).stdout.split())
        lic = [f for f in top if re.match(r"(?i)^(licen[cs]e|copying)", f)]
        # 已检出的其他题的路径要保留：合并 sparse 列表
        prev = _git("sparse-checkout", "list", cwd=d).stdout.split()
        want = sorted(set(prev) | set(paths) | set(lic))
        _git("sparse-checkout", "set", "--no-cone", *want, cwd=d)
        r = _git("read-tree", "-mu", "HEAD", cwd=d)
        if r.returncode:
            return {**ref, "status": f"checkout failed: {r.stderr.strip()[-200:]}"}
    except subprocess.TimeoutExpired:
        return {**ref, "status": "git timeout"}
    files = []
    for p in paths:
        if p in listed:
            files.append(p)
        else:
            files += [f for f in listed if f.startswith(p.rstrip("/") + "/")]
    out = {**ref, "paths": paths, "commit": _git("rev-parse", "HEAD", cwd=d).stdout.strip(),
           "license": detect_license(d)}
    missing = [p for p in paths if p not in listed and not any(f.startswith(p.rstrip("/") + "/") for f in listed)]
    if not files:
        out["status"] = "no files: " + ", ".join(missing)[:200]
        return out
    if out["role"] in ("seed", "oracle") and out["license"] not in PERMISSIVE:
        out["role"], out["status"] = "related", f"license {out['license']}: 只读参考，不得复制代码"
    else:
        out["status"] = "ok" + (f" (缺 {', '.join(missing)[:120]})" if missing else "")
    out["files"] = [str((d / f).relative_to(REPO)) for f in sorted(files)]
    return out


def fetch(slug: str) -> list[dict]:
    refs = [fetch_one(r, slug) for r in load(slug)]
    save(slug, [{k: v for k, v in r.items() if k != "files"} for r in refs])
    return refs


def files(slug: str, roles=ROLES) -> list[str]:
    """已检出的参考文件（相对仓库路径）。"""
    out = []
    for r in load(slug):
        if r.get("role") not in roles or not str(r.get("status", "")).startswith("ok"):
            continue
        d = local_dir(r["repo"])
        for p in r.get("paths", []):
            f = d / p
            if f.is_file():
                out.append(str(f.relative_to(REPO)))
            elif f.is_dir():
                out += [str(x.relative_to(REPO)) for x in sorted(f.rglob("*")) if x.is_file()]
    return out


# ---------- 兜底选择 ----------

def keyword_pick(slug: str, text: str, limit: int = 3) -> list[dict]:
    """按 catalog 关键词给题面打分（题名命中权重高）。只返回真正相关的条目；无关时返回空，不硬塞错误的 seed。"""
    low = text.lower()
    name = slug.lower().replace("_", "-")
    scored = []
    for key, e in catalog().items():
        if e.get("match") == ["*"]:
            continue
        score = sum(5 * (k in name) + low.count(k) for k in e.get("match", []))
        if score >= 2:
            scored.append((score, key, e))
    scored.sort(key=lambda x: -x[0])
    picked, seen = [], set()
    for want in ("seed", None):
        for _, key, e in scored:
            if key in seen or (want and e["role"] != want) or len(picked) >= limit:
                continue
            if want == "seed" and picked:
                break
            picked.append(e)
            seen.add(key)
    return [{"repo": e["repo"], "role": e["role"], "paths": e["paths"], "why": "关键词兜底：" + e["why"]} for e in picked]


def spec_ref(slug: str) -> dict:
    e = catalog()["tensara-problems"]
    return {"repo": e["repo"], "role": "spec", "paths": [p.replace("{slug}", slug) for p in e["paths"]], "why": e["why"]}


def has_seed(refs: list[dict]) -> bool:
    return any(r.get("role") == "seed" and str(r.get("status", "")).startswith("ok") for r in refs)
