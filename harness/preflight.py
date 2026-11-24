"""Check a schedule, or compile a draft/region inside its full kernel scaffold."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from harness.lint.rules import lint
from harness.local.compiler import BuildError, build_cuda
from harness.local.cute_backend import CandidateError
from harness.schedule import lower, ScheduleError


def replace_region(source, lang, region, fragment):
    prefix = "//" if lang == "cuda" else "#"
    lines = source.splitlines(keepends=True)
    bounds = []
    for tag in ("@region", "@end-region"):
        matches = [i for i, line in enumerate(lines) if line.strip() == f"{prefix} {tag} {region}"]
        if len(matches) != 1:
            raise ScheduleError(f"region {region}: expected exactly one {tag} marker")
        bounds.append(matches[0])
    start, end = bounds
    if start >= end:
        raise ScheduleError(f"region {region}: reversed markers")
    return "".join(lines[:start+1]) + fragment.rstrip("\n") + "\n" + "".join(lines[end:])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", type=Path, required=True)
    ap.add_argument("--problem", help="required for CuTe JIT specialization")
    ap.add_argument("--case-index", type=int, default=0)
    ap.add_argument("--arch", default=os.environ.get("HARNESS_CUDA_ARCH", "sm_90a"))
    ap.add_argument("--region")
    ap.add_argument("--fragment", type=Path)
    ap.add_argument("--check-only", action="store_true", help="lower schedule and lint without a compiler")
    ap.add_argument("--emit", type=Path, help="write the lowered translation unit after static checks")
    a = ap.parse_args(argv)
    lang = {".cu": "cuda", ".py": "cute"}.get(a.file.suffix)
    if not lang or bool(a.region) != bool(a.fragment):
        ap.error("expected .cu or .py and a paired --region/--fragment")
    if not a.check_only and lang == "cute" and not a.problem:
        ap.error("CuTe compilation needs --problem to create representative typed arguments")
    result = {}
    try:
        draft = a.file.read_text()
        if a.region:
            draft = replace_region(draft, lang, a.region, a.fragment.read_text())
        source, schedule = lower(draft, lang)
        if a.problem:
            problem_dir = Path(__file__).resolve().parents[1] / "problems" / a.problem
            if (problem_dir / "scalar.ref").is_file():
                from harness.map_ir import verify
                source = verify(source, (problem_dir / "scalar.ref").read_text().strip())
            if "// @fp32 " in source:
                from harness.fpcheck import check
                source = check(source, (problem_dir / "epilogue.ref").read_text().strip())
        from harness import rules
        result.update(schedule=schedule, source_sha=hashlib.sha256(source.encode()).hexdigest(),
                      region=a.region, lint=lint(source, lang),
                      rules=rules.run(source, lang, (schedule or {}).get("plan")))
        if not result["lint"]["ok"]:
            result["status"] = "lint_error"
        elif any(f["severity"] == "error" for f in result["rules"]):
            result["status"] = "rule_error"
        else:
            if a.emit:
                a.emit.write_text(source)
            result["status"] = "checked"
            if not a.check_only:
                with tempfile.TemporaryDirectory() as tmp:
                    p = Path(tmp) / a.file.name
                    p.write_text(source)
                    if lang == "cuda":
                        _, result["compiler"] = build_cuda(p, a.arch, Path(tmp) / "build")
                    else:
                        import torch
                        if not torch.cuda.is_available():
                            raise OSError("CuTe JIT specialization requires a CUDA device")
                        from harness.local.run import load_spec, load_cute
                        spec = load_spec(a.problem)
                        if not 0 <= a.case_index < len(spec.CASES):
                            raise ValueError("case index outside performance cases")
                        case = spec.CASES[a.case_index]
                        args, _ = spec.make_args(case, torch.Generator(device="cuda").manual_seed(7))
                        prepare = load_cute(p, a.arch, inspect_binary=True)
                        result.update(case=spec.case_name(case), compiler=prepare.compiler)
                        prepare(args)
                result["status"] = "compiled"
    except BuildError as exc:
        result.update(status="compile_error", compiler=exc.feedback)
    except CandidateError as exc:
        result.update(status="compile_error", detail=str(exc)[-3000:])
    except (SyntaxError, ValueError, RecursionError) as exc:
        result.update(status="invalid", detail=str(exc))
    except (OSError, ImportError, subprocess.SubprocessError) as exc:
        result.update(status="unavailable", detail=str(exc))
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] in ("checked", "compiled") else 2


if __name__ == "__main__":
    raise SystemExit(main())
