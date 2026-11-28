"""python -m harness.contract <sync|show|list|update|unresolved|check|compare> --problem SLUG

sync        从题面/起始代码/problem.toml/本账号 ACCEPTED 源码推导字段，有变化就新建版本
show        打印最新（或 --version N）版本
list        列出全部版本的版本号、创建时间、计分口径
update      人工核实字段：--fields '{"numerical_tolerance": {"atol": 1e-5}}' --note "题面第 3 段" [--material FILE]
            [--status verified|contradicted|unknown]
unresolved  列出未核实/矛盾的字段
check       提交前检查：必需字段是否核实、候选是否含已核实签名（--file F）
compare     官网对照：--before SHA --after SHA（源码 sha256），按当前口径的全部样本中位数给 BETTER/UNCERTAIN/...
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

from . import (REPO, ContractError, compare, load, missing_for_submission, official_samples, signature_check,
               sync, unresolved, update, versions)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sync", "show", "list", "update", "unresolved", "check", "compare"])
    ap.add_argument("--problem", required=True)
    ap.add_argument("--version", type=int)
    ap.add_argument("--fields")
    ap.add_argument("--note", default="")
    ap.add_argument("--material", type=Path)
    ap.add_argument("--status", default="verified")
    ap.add_argument("--file", type=Path)
    ap.add_argument("--before")
    ap.add_argument("--after")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "sync":
            out = sync(a.problem)
            out = {k: out[k] for k in ("contract_version", "created_at", "scoring_key")} | {
                "unresolved": len(unresolved(out)), "missing_for_submission": missing_for_submission(out)}
        elif a.cmd == "show":
            out = load(a.problem, a.version) or {"status": "no contract; run sync"}
        elif a.cmd == "list":
            out = [{k: v[k] for k in ("contract_version", "created_at", "scoring_key")} for v in versions(a.problem)]
        elif a.cmd == "update":
            if not a.fields:
                ap.error("update needs --fields JSON")
            if not a.note:
                ap.error("update needs --note describing the evidence")
            out = update(a.problem, json.loads(a.fields), a.note, a.material, status=a.status)
            out = {"contract_version": out["contract_version"], "scoring_key": out["scoring_key"]}
        elif a.cmd == "unresolved":
            p = sync(a.problem)
            out = {k: p["fields"][k]["status"] for k in unresolved(p)}
        elif a.cmd == "check":
            p = sync(a.problem)
            missing = missing_for_submission(p)
            lang = tomllib.loads((REPO / "problems" / a.problem / "problem.toml").read_text()).get("lang", "cuda")
            sig = signature_check(p, a.file.read_text(), lang) if a.file else None
            out = {"ok": not missing and not sig, "missing": missing, "signature": sig}
        else:
            p = sync(a.problem)
            contest = tomllib.loads((REPO / "problems" / a.problem / "problem.toml").read_text())["contest"]
            out = compare(official_samples(a.problem, contest, a.before, p),
                          official_samples(a.problem, contest, a.after, p), p, a.before == a.after)
    except ContractError as exc:
        print(json.dumps({"status": "ContractError", "reason": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
