"""Compile snapshots of an unfinished named CUDA/CuTe region from newline-delimited JSON."""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from harness.preflight import main as preflight


def seal(prefix, lang):
    # Ignore delimiters inside comments and literals when balancing the draft.
    cleaned = re.sub(r'''(?s:/\*.*?\*/)|//[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' ''',
                     "", prefix, flags=re.X)
    if lang == "cute":
        cleaned = re.sub(r"#[^\n]*", "", cleaned)
    stack = []
    closing = {"(": ")", "[": "]", "{": "}"}
    for char in cleaned:
        if char in closing:
            stack.append(closing[char])
        elif char in closing.values():
            if not stack or stack.pop() != char:
                raise ValueError("unmatched closing delimiter")
    suffix = ""
    if lang == "cute":
        suffix = "".join(reversed(stack))
        if (prefix + suffix).rstrip().endswith(":"):
            last = prefix.rstrip().splitlines()[-1]
            suffix += "\n" + " " * (len(last) - len(last.lstrip()) + 4) + "pass"
    else:
        while stack and stack[-1] != "}":
            suffix += stack.pop()
        if not (prefix + suffix).rstrip().endswith((";", "{", "}")):
            suffix += ";"
        suffix += "".join(reversed(stack))
    return prefix + suffix + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--region", required=True)
    parser.add_argument("--problem", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        fragment = Path(tmp) / "fragment"
        for line in sys.stdin:
            try:
                prefix = json.loads(line)["prefix"]
                fragment.write_text(seal(prefix, "cuda" if args.file.suffix == ".cu" else "cute"))
                preflight(["--file", str(args.file), "--problem", args.problem, "--region", args.region,
                           "--fragment", str(fragment)])
            except (ValueError, KeyError, TypeError) as exc:
                print(json.dumps({"status": "invalid_prefix", "detail": str(exc)}))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
