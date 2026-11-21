"""python -m harness.lint --lang cuda|triton|cute FILE  → JSON；退出码 0 通过 / 1 有 error。"""
import argparse, json, sys
from pathlib import Path
from .rules import lint

ap = argparse.ArgumentParser()
ap.add_argument("--lang", required=True)
ap.add_argument("file", type=Path)
a = ap.parse_args()
res = lint(a.file.read_text(), a.lang)
print(json.dumps(res, ensure_ascii=False))
sys.exit(0 if res["ok"] else 1)
