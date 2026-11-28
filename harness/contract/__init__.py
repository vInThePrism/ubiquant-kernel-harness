"""带证据的题目合同（移植 ForgeKernel 竞赛 harness 的 contracts / scoring 语义，Apache-2.0，重写实现）。

每道题一组不可变版本：archive/contracts/<slug>/v<N>/{profile.json, contract.sha256, materials/}。
profile.fields 里每个字段：{value, status: unknown|verified|contradicted, source, last_checked}。
source = {kind: problem_statement|starter_code|official_docs|user_supplied|platform_feedback, artifact, quote_or_note, sha256}。

- sync：从题面（spec/，gitignore）、起始代码、problem.toml、本账号 ACCEPTED 的官网源码推导字段，
  合并人工覆盖（overrides.json）；字段或证据有变化就新建版本，旧版本不改。两个来源说法不一样时记为 contradicted。
- 计分口径（contest_id + scoring_version + ranking_metric + score_direction + runtime_unit）不同的成绩互不可比，
  例如 T_std 变了：旧成绩不能当新口径下的父版本（ForgeKernel 的 INCOMPARABLE）。
- compare：官网对照 BETTER / UNCERTAIN / NO_CONFIRMED_GAIN / INCOMPARABLE，用两版各自全部同口径样本的中位数，
  容差 = 合同 noise_floor，未核实时取父版 1%（ForgeKernel 的 one_percent_fallback）。
- missing_for_submission / signature_check：提交前必须已核实 packaging_format、required_files、entrypoint、signature，
  且候选里有与已核实签名一致的函数定义（参数名可以不同，类型须逐字一致）。

合同目录含题面摘录，按赛事规则不得传播，已在 .gitignore 里排除。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import tomllib
from pathlib import Path
from statistics import median

REPO = Path(__file__).resolve().parents[2]
UNKNOWN = "UNKNOWN"
FIELDS = """title contest_id problem_revision task_type semantics input_spec output_spec
supported_dtypes shape_constraints stride_layout_constraints alignment aliasing special_cases
numerical_tolerance accumulator overflow randomness approximation side_effects device_placement
standard required_files entrypoint signature starter_regions allowed_headers allowed_libraries
compile_flags target_arch multi_kernel_allowed workspace_allowed dynamic_allocation_allowed
host_dispatch_allowed gpu_model sm_count driver_version cuda_version compiler_version
score_direction score_definition scoring_version ranking_metric runtime_unit noise_floor
returned_metrics correctness_rule per_case_aggregation submission_limits timeout_and_resource_limits
intermediate_verdicts failure_penalties baseline leaderboard packaging_format archive_name
prohibited_symbols source_character_limit platform_headers""".split()
KINDS = {"problem_statement", "starter_code", "official_docs", "user_supplied", "platform_feedback"}
STATUSES = {"unknown", "verified", "contradicted"}
SUBMISSION_FIELDS = ("packaging_format", "required_files", "entrypoint", "signature")
BLOCKING_CONTRADICTIONS = ("task_type", "semantics", "signature", "entrypoint", "starter_regions", "allowed_headers",
                           "allowed_libraries", "prohibited_symbols", "source_character_limit")
SCORING_FIELDS = ("contest_id", "scoring_version", "ranking_metric", "score_direction", "runtime_unit")


class ContractError(ValueError):
    pass


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _encoded(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def root(slug: str, repo: Path = REPO) -> Path:
    return repo / "archive" / "contracts" / slug


def unknown() -> dict:
    return {"value": UNKNOWN, "status": "unknown", "source": None, "last_checked": _now()}


def entry(value, kind: str, artifact: str, note: str, data: bytes | None = None) -> dict:
    assert kind in KINDS, kind
    return {"value": value, "status": "verified", "last_checked": _now(),
            "source": {"kind": kind, "artifact": artifact, "quote_or_note": note[:300],
                       "sha256": _sha(data) if data is not None else None}}


def verified(profile: dict | None, key: str, required: bool = False):
    field = ((profile or {}).get("fields") or {}).get(key) or {"status": "unknown"}
    value = field.get("value") if field.get("status") == "verified" else None
    if required and value is None:
        raise ContractError(f"contract field requires verification: {key}")
    return value


# ---------------------------------------------------------------- evidence

_SIG_CUDA = re.compile(r'extern\s+"C"\s+(?:__host__\s+)?void\s+solution\s*\([^)]*\)', re.S)
_SIG_CUTE = re.compile(r"def\s+solution\s*\([^)]*\)", re.S)
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def _signature(text: str, lang: str) -> str | None:
    code = _COMMENT.sub(" ", text) if lang == "cuda" else re.sub(r"#[^\n]*", " ", text)
    m = (_SIG_CUDA if lang == "cuda" else _SIG_CUTE).search(code)
    return " ".join(m.group(0).split()) if m else None


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _accepted_source(slug: str, contest: str, repo: Path) -> tuple[str, bytes, str] | None:
    """本账号这题已 ACCEPTED 的官网源码（官方回执 = platform_feedback 证据）。"""
    baseline = repo / "problems" / slug / "official_baseline.json"
    try:
        rec = json.loads(baseline.read_text())
        src = repo / rec["file"]
        data = src.read_bytes()
        if rec.get("status") == "ACCEPTED" and _sha(data) == rec.get("source_sha"):
            return rec.get("url") or rec.get("submission_id") or "official_baseline.json", data, src.name
    except (OSError, ValueError, KeyError, TypeError):
        pass
    log = repo / "archive" / "platform_results.jsonl"
    try:
        lines = log.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if (r.get("cmd") == "submit" and r.get("problem") == slug and r.get("contest") == contest
                and r.get("status") == "ACCEPTED" and r.get("file")):
            data = _read((repo / r["file"]) if not Path(r["file"]).is_absolute() else Path(r["file"]))
            if data is not None and _sha(data)[:16] == r.get("code_sha256"):
                return r.get("url") or r.get("submission_id") or "platform_results.jsonl", data, Path(r["file"]).name
    return None


def derive(slug: str, repo: Path = REPO) -> tuple[dict, dict[str, bytes]]:
    """(推导出的字段, 证据文件名 -> 字节)。只填有证据的字段；同一字段多个来源说法不同则 contradicted。"""
    pd = repo / "problems" / slug
    toml_bytes = _read(pd / "problem.toml") or b""
    cfg = tomllib.loads(toml_bytes.decode()) if toml_bytes else {}
    lang = cfg.get("lang", "cuda")
    ext = ".cu" if lang == "cuda" else ".py"
    materials: dict[str, bytes] = {}
    if toml_bytes:
        materials["problem.toml"] = toml_bytes
    statement = _read(pd / "spec" / "problem.md") or _read(pd / "spec" / "problem_latex.md")
    starter = _read(pd / "spec" / ("starter" + ext))
    if statement is not None:
        materials["statement.md"] = statement
    if starter is not None:
        materials["starter" + ext] = starter
    accepted = _accepted_source(slug, cfg.get("contest", ""), repo)
    if accepted:
        materials["accepted" + ext] = accepted[1]
    text = (statement or b"").decode("utf-8", errors="replace")
    found: dict[str, list[dict]] = {}

    def add(key, e):
        found.setdefault(key, []).append(e)

    if cfg.get("contest"):
        add("contest_id", entry(cfg["contest"], "user_supplied", "problem.toml", "contest in problem.toml", toml_bytes))
    for data, kind, artifact in ((starter, "starter_code", "starter" + ext),
                                 (accepted[1] if accepted else None, "platform_feedback",
                                  accepted[0] if accepted else "")):
        if data is None:
            continue
        sig = _signature(data.decode("utf-8", errors="replace"), lang)
        if sig:
            add("signature", entry(sig, kind, artifact, "signature in " + artifact, data))
            add("entrypoint", entry("solution", kind, artifact, "entrypoint in " + artifact, data))
            add("required_files", entry([Path(cfg.get("solution", "solution" + ext)).name], kind, artifact,
                                        "single editor source", data))
            add("packaging_format", entry("single source pasted into the web editor", kind, artifact,
                                          "the editor holds exactly one source", data))
    if text:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        add("semantics", entry(" ".join(lines[:6])[:600], "problem_statement", "statement.md",
                               "opening sentences of the statement", statement))
        formula = next((l for l in lines if re.search(r"min\s*\(\s*1\.5", l)), None)
        if formula:
            add("score_definition", entry(formula, "problem_statement", "statement.md", formula, statement))
            add("ranking_metric", entry("official_score", "problem_statement", "statement.md", formula, statement))
            add("score_direction", entry("maximize", "problem_statement", "statement.md", formula, statement))
        if re.search(r"\bH20\b", text):
            add("gpu_model", entry("NVIDIA H20", "problem_statement", "statement.md", "H20 named in statement", statement))
            add("target_arch", entry("sm_90", "problem_statement", "statement.md", "H20 is Hopper sm_90", statement))
        banned = [s for s, pat in (("thrust", r"\bThrust\b"), ("std::sort", r"std::sort"),
                                   ("std::stable_sort", r"std::stable_sort"), ("qsort", r"\bqsort\b"))
                  if re.search(pat, text, re.I)]
        if banned:
            add("prohibited_symbols", entry(banned, "problem_statement", "statement.md",
                                            "prohibited in statement: " + ", ".join(banned), statement))
        m = re.search(r"(\d{6})\s*(?:characters|字符)", text)
        if m:
            add("source_character_limit", entry(int(m.group(1)), "problem_statement", "statement.md", m.group(0),
                                                statement))
    if cfg.get("base") is not None or cfg.get("t_std_ms") is not None:
        base, t_std = cfg.get("base"), cfg.get("t_std_ms")
        note = f"base={base} t_std_ms={t_std} in problem.toml"
        add("scoring_version", entry(f"base={base};T_std_ms={t_std}", "user_supplied", "problem.toml", note, toml_bytes))
        add("baseline", entry({"base": base, "t_std_ms": t_std}, "user_supplied", "problem.toml", note, toml_bytes))
    # 记账单位固定：autosubmit.parsers.to_us 把详情页的 ms/µs 一律换成 µs 写进 platform_results.jsonl
    add("runtime_unit", entry("us", "platform_feedback", "autosubmit/parsers.py",
                              "platform detail page times converted to microseconds by autosubmit.parsers.to_us"))
    sigs = found.get("signature", [])
    if len(sigs) == 2 and _definition_pattern(sigs[0]["value"]).search(
            " ".join(re.findall(r"[A-Za-z_]\w*|\d+|[^\s]", sigs[1]["value"]))):
        found["signature"] = sigs[:1]     # 已通过的源码只改了参数名：与起始代码一致，不算矛盾
    fields = {}
    for key, entries in found.items():
        values = {json.dumps(e["value"], sort_keys=True, ensure_ascii=False) for e in entries}
        if len(values) == 1:
            fields[key] = entries[0]
        else:
            fields[key] = {"value": [e["value"] for e in entries], "status": "contradicted", "last_checked": _now(),
                           "source": [e["source"] for e in entries]}
    return fields, materials


# ---------------------------------------------------------------- versions

def _versions(slug: str, repo: Path) -> list[int]:
    base = root(slug, repo)
    return sorted(int(p.name[1:]) for p in base.glob("v[0-9]*") if p.is_dir() and p.name[1:].isdigit())


def load(slug: str, version: int | None = None, repo: Path = REPO) -> dict | None:
    versions = _versions(slug, repo)
    if not versions:
        return None
    number = versions[-1] if version is None else version
    if number not in versions:
        raise ContractError(f"unknown contract version {number}")
    directory = root(slug, repo) / f"v{number}"
    profile = json.loads((directory / "profile.json").read_text(encoding="utf-8"))
    manifest = {p.name: _sha(p.read_bytes()) for p in sorted((directory / "materials").glob("*")) if p.is_file()}
    if manifest != profile["material_sha256"] or _sha(_encoded(profile)) != (directory / "contract.sha256").read_text().strip():
        raise ContractError(f"contract v{number} or its evidence changed after it was written")
    return profile


def versions(slug: str, repo: Path = REPO) -> list[dict]:
    return [load(slug, v, repo) for v in _versions(slug, repo)]


def contract_sha(profile: dict) -> str:
    return _sha(_encoded(profile))


def _overrides(slug: str, repo: Path) -> dict:
    try:
        return json.loads((root(slug, repo) / "overrides.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _merge(derived: dict, overrides: dict) -> dict:
    fields = {key: unknown() for key in FIELDS}
    fields.update(derived)
    for key, override in overrides.items():
        current = fields.get(key)
        if (current and current.get("status") == "verified" and override.get("status") == "verified"
                and current["value"] != override["value"]):
            fields[key] = {"value": [current["value"], override["value"]], "status": "contradicted",
                           "last_checked": _now(), "source": [current["source"], override["source"]]}
        else:
            fields[key] = override
    return fields


def _comparable_view(fields: dict) -> dict:
    return {k: {kk: v for kk, v in f.items() if kk != "last_checked"} for k, f in fields.items()}


def sync(slug: str, repo: Path = REPO) -> dict:
    """推导 + 合并人工覆盖；与最新版本不同就新建版本。返回最新版本。"""
    if not (repo / "problems" / slug / "problem.toml").is_file():
        raise ContractError(f"problems/{slug}/problem.toml missing: no evidence to build a contract")
    derived, materials = derive(slug, repo)
    fields = _merge(derived, _overrides(slug, repo))
    manifest = {name: _sha(data) for name, data in sorted(materials.items())}
    latest = load(slug, None, repo)
    if latest and _comparable_view(latest["fields"]) == _comparable_view(fields) and latest["material_sha256"] == manifest:
        return latest
    number = (latest["contract_version"] + 1) if latest else 1
    profile = {"schema_version": 1, "problem_id": slug, "contract_version": number, "created_at": _now(),
               "created_ts": time.time(), "fields": fields, "material_sha256": manifest,
               "scoring_key": None}
    profile["scoring_key"] = scoring_key(profile)
    directory = root(slug, repo) / f"v{number}"
    tmp = directory.with_name(directory.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "materials").mkdir(parents=True)
    for name, data in materials.items():
        (tmp / "materials" / name).write_bytes(data)
    (tmp / "profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=1), encoding="utf-8")
    (tmp / "contract.sha256").write_text(contract_sha(profile) + "\n")
    os.replace(tmp, directory)
    return profile


def update(slug: str, values: dict, note: str, material: Path | None = None, repo: Path = REPO,
           status: str = "verified") -> dict:
    """人工核实（或标记矛盾）若干字段，写进 overrides.json 后 sync 出新版本。"""
    if status not in STATUSES:
        raise ContractError(f"status must be one of {sorted(STATUSES)}")
    unknown_keys = [k for k in values if k not in FIELDS]
    if unknown_keys:
        raise ContractError(f"unknown contract fields: {unknown_keys}")
    data = material.read_bytes() if material else None
    overrides = _overrides(slug, repo)
    for key, value in values.items():
        overrides[key] = ({"value": value, "status": status, "last_checked": _now(),
                           "source": {"kind": "user_supplied", "artifact": material.name if material else "manual",
                                      "quote_or_note": note[:300], "sha256": _sha(data) if data else None}}
                          if status != "unknown" else unknown())
    path = root(slug, repo) / "overrides.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overrides, ensure_ascii=False, indent=1), encoding="utf-8")
    return sync(slug, repo)


def unresolved(profile: dict) -> list[str]:
    return [k for k, f in profile["fields"].items() if f.get("status") != "verified"]


# ---------------------------------------------------------------- comparability

def scoring_key(profile: dict) -> list | None:
    values = [verified(profile, k) for k in SCORING_FIELDS]
    if values[0] is None or values[1] is None:
        return None                       # 比赛或计分版本未核实：任何成绩都不可比
    return values


def version_at(slug: str, ts: float, repo: Path = REPO) -> dict | None:
    """ts 时刻生效的合同版本；早于 v1 的成绩归到 v1（v1 由第一次 sync 回填）。"""
    rows = versions(slug, repo)
    if not rows:
        return None
    chosen = rows[0]
    for profile in rows:
        if profile.get("created_ts", 0) <= ts:
            chosen = profile
    return chosen


def comparable(slug: str, ts: float | None, profile: dict | None, repo: Path = REPO) -> bool:
    if profile is None or ts is None:
        return profile is None            # 没有合同时不做口径过滤（旧行为）
    then = version_at(slug, ts, repo)
    return bool(then) and profile.get("scoring_key") is not None and then.get("scoring_key") == profile["scoring_key"]


def _row_ts(row: dict) -> float | None:
    for key in ("ts", "imported_at"):
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError):
            continue
        return value / 1e9 if value > 1e15 else value
    return None


def row_comparable(slug: str, row: dict, profile: dict | None, repo: Path = REPO) -> bool:
    """一条成绩记录（rounds / platform_results / official_baseline）是否与当前合同同一计分口径。"""
    if profile is None:
        return True
    if row.get("scoring_key") is not None:
        return row["scoring_key"] == profile.get("scoring_key")
    ts = _row_ts(row)
    if ts is None:
        first = versions(slug, repo)
        return bool(first) and first[0].get("scoring_key") == profile.get("scoring_key")
    return comparable(slug, ts, profile, repo)


def official_samples(slug: str, contest: str, source_sha: str, profile: dict | None, repo: Path = REPO) -> list[dict]:
    """某份源码在当前计分口径下的全部 ACCEPTED 官网样本（按 platform_results.jsonl 的 code_sha256 前缀匹配）。"""
    try:
        lines = (repo / "archive" / "platform_results.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if (r.get("cmd") == "submit" and r.get("contest") == contest and r.get("problem") == slug
                and r.get("code_sha256") == source_sha[:16] and r.get("status") == "ACCEPTED"
                and not r.get("cached") and isinstance(r.get("total_us"), (int, float))
                and comparable(slug, r.get("ts"), profile, repo)):
            out.append({"total_us": r["total_us"], "points": r.get("points"), "submission_id": r.get("submission_id")})
    return out


# ---------------------------------------------------------------- comparison

def _cap(profile: dict | None) -> float | None:
    base = (verified(profile, "baseline") or {}).get("base") if isinstance(verified(profile, "baseline"), dict) else None
    return 1.5 * float(base) if base else None


def compare(before: list[dict], after: list[dict], profile: dict | None, same_source: bool = False) -> dict:
    """ForgeKernel comparison_detail：两版各自样本的中位数比较。

    指标：合同 ranking_metric 已核实为 official_score 时比积分（maximize）；两边积分都在 1.5 倍封顶时，
    积分相同，改按总时间比（排名靠时间区分，这是对 ForgeKernel 的补充）。ranking_metric 未核实时按总时间（minimize）。"""
    if same_source:
        return {"outcome": "NO_CONFIRMED_GAIN", "reason": "same source"}
    if not before or not after:
        return {"outcome": "INCOMPARABLE", "reason": "no comparable official samples"}
    if profile is not None and profile.get("scoring_key") is None:
        return {"outcome": "INCOMPARABLE", "reason": "contest_id or scoring_version not verified"}
    metric = verified(profile, "ranking_metric") or "official_runtime"
    metric_source = "contract" if verified(profile, "ranking_metric") else "fallback_runtime"
    points = [s.get("points") for s in before + after]
    use_points = metric == "official_score" and all(isinstance(p, (int, float)) for p in points)
    detail = {"metric": "official_score" if use_points else "official_runtime", "metric_source": metric_source,
              "before_samples": len(before), "after_samples": len(after)}
    if use_points:
        b, a = median(s["points"] for s in before), median(s["points"] for s in after)
        cap = _cap(profile)
        if cap and b >= cap - 1e-9 and a >= cap - 1e-9:
            use_points = False
            detail.update(metric="official_runtime", capped_tiebreak=True)
    if use_points:
        improvement = a - b
    else:
        b, a = median(s["total_us"] for s in before), median(s["total_us"] for s in after)
        improvement = b - a
    detail.update(before=b, after=a, improvement=improvement)
    if improvement <= 0:
        return {"outcome": "NO_CONFIRMED_GAIN", **detail}
    floor = verified(profile, "noise_floor")
    if isinstance(floor, dict):
        floor = floor.get("official_score" if use_points else "official_runtime")
    tolerance = float(floor) if isinstance(floor, (int, float)) else 0.01 * abs(b)
    detail.update(tolerance=tolerance,
                  tolerance_source="contract_noise_floor" if isinstance(floor, (int, float)) else "one_percent_fallback")
    return {"outcome": "UNCERTAIN" if improvement <= tolerance else "BETTER", **detail}


# ---------------------------------------------------------------- submission gate

def missing_for_submission(profile: dict | None) -> list[str]:
    if profile is None:
        return list(SUBMISSION_FIELDS)
    missing = [k for k in SUBMISSION_FIELDS if profile["fields"].get(k, {}).get("status") != "verified"]
    missing += [f"{k} (contradicted)" for k in BLOCKING_CONTRADICTIONS
                if profile["fields"].get(k, {}).get("status") == "contradicted"]
    return missing


_TYPE_WORDS = set("const volatile typename struct class union enum void bool char signed unsigned short int long "
                  "float double auto wchar_t size_t".split())


def _definition_pattern(signature: str) -> re.Pattern:
    """签名逐 token 匹配，简单命名参数的参数名可以换（移植 ForgeKernel candidates._definition_pattern 的规则）。"""
    tokens = r"[A-Za-z_]\w*|\d+|[^\s]"
    units = re.findall(tokens, signature.rstrip().rstrip(";"))
    pattern = [re.escape(u) for u in units]
    start = units.index("(", units.index("solution")) + 1
    ident = r"(?!(?:" + "|".join(sorted(_TYPE_WORDS)) + r")\b)[A-Za-z_]\w*"
    for end in range(start, len(units)):
        if units[end] not in {",", ")"}:
            continue
        arg = units[start:end]
        if (len(arg) > 1 and re.fullmatch(r"[A-Za-z_]\w*", arg[-1]) and arg[-1] not in _TYPE_WORDS
                and all(re.fullmatch(r"[A-Za-z_]\w*|[*&:]", u) for u in arg)):
            pattern[end - 1] = ident
        if units[end] == ")":
            break
        start = end + 1
    return re.compile(r"(?<!\S)" + " ".join(pattern))


def signature_check(profile: dict | None, source: str, lang: str = "cuda") -> str | None:
    """None = 通过；否则返回原因。签名未核实时不检查（由 missing_for_submission 拦）。"""
    signature = verified(profile, "signature")
    if not isinstance(signature, str):
        return None
    code = _COMMENT.sub(" ", source) if lang == "cuda" else re.sub(r"#[^\n]*", " ", source)
    units = " ".join(re.findall(r"[A-Za-z_]\w*|\d+|[^\s]", code))
    if not _definition_pattern(signature).search(units):
        return f"candidate does not define the verified signature: {signature}"
    limit = verified(profile, "source_character_limit")
    if isinstance(limit, int) and len(source.encode("utf-16-le")) // 2 > limit:
        return f"source exceeds the verified character limit {limit}"
    return None


def prompt_block(profile: dict | None) -> str:
    """附在编码/反思 prompt 里：已核实的正确性相关字段 + 未核实字段数（约 100–400 字符）。"""
    if not profile:
        return ""
    keys = ("signature", "shape_constraints", "numerical_tolerance", "supported_dtypes", "special_cases",
            "aliasing", "accumulator", "output_spec", "starter_regions", "prohibited_symbols")
    rows = [f"- {k}: {json.dumps(verified(profile, k), ensure_ascii=False)[:200]}" for k in keys
            if verified(profile, k) is not None]
    bad = [k for k, f in profile["fields"].items() if f.get("status") == "contradicted"]
    open_n = len(unresolved(profile)) - len(bad)
    text = f"\n## 题目合同 v{profile['contract_version']}（已核实字段；未核实 {open_n} 项"
    text += f"，矛盾：{', '.join(bad)}）\n" if bad else "）\n"
    return text + ("\n".join(rows) + "\n" if rows else "")
