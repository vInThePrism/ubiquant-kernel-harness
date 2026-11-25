"""Toolchain/hardware probes certified on the real platform (one Run each).

`inject(source)` wraps any CUDA solution: the original entry is renamed, and a new
`extern "C" void solution(...)` prints one probe report on its first call and then forwards every
argument unchanged, so the Run still answers its sample correctly.

The arch probe settles what the platform's nvcc build actually contains:
  * __CUDA_ARCH__, __CUDA_ARCH_FEAT_SM90_ALL, __CUDA_ARCH_SPECIFIC__ as seen by the code that RAN;
  * whether a guarded sm_90a-only instruction (wgmma.fence) executed;
  * host-side nvcc version and __CUDA_ARCH_LIST__, cudaFuncGetAttributes binary/ptx versions,
    runtime/driver versions and the device.

`parse(stdout)` reads the `KH_PROBE` lines; `facts(report)` turns them into knowledge entries
(docs/knowledge/facts.json) marked certified or refuted with the raw lines as evidence.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

PROBE = r'''
// ---- KH_ARCH_PROBE (harness/probe): prints one report on the first call, then forwards ----
#include <cstdio>
#include <cuda_runtime.h>
#define KH_PROBE_STR2(x) #x
#define KH_PROBE_STR(x) KH_PROBE_STR2(x)
namespace kh_probe {
__global__ void __launch_bounds__(128, 1) arch_kernel(int* out) {
    int v[6] = {-1, 0, 0, 0, 0, 0};
#if defined(__CUDA_ARCH__)
    v[0] = __CUDA_ARCH__;
#endif
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    v[1] = 1;
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");   // sm_90a-only; all 128 threads = one warpgroup
    v[4] = 1;
#endif
#if defined(__CUDA_ARCH_SPECIFIC__)
    v[2] = __CUDA_ARCH_SPECIFIC__;
#endif
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    v[3] = __CUDA_ARCH_FAMILY_SPECIFIC__;
#endif
    if (threadIdx.x == 0)
        for (int i = 0; i < 6; ++i) out[i] = v[i];
}
static void report_once() {
    static bool done = false;
    if (done) return;
    done = true;
    printf("KH_PROBE host nvcc=%d.%d.%d arch_list=%s cplusplus=%ld rdc=%d\n", __CUDACC_VER_MAJOR__,
           __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__,
#if defined(__CUDA_ARCH_LIST__)
           KH_PROBE_STR(__CUDA_ARCH_LIST__),
#else
           "undefined",
#endif
           (long)__cplusplus,
#if defined(__CUDACC_RDC__)
           1
#else
           0
#endif
    );
    int rt = 0, drv = 0, dev = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    cudaGetDevice(&dev);
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess)
        printf("KH_PROBE device name=\"%s\" cc=%d.%d sms=%d runtime=%d driver=%d\n", p.name, p.major, p.minor,
               p.multiProcessorCount, rt, drv);
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, arch_kernel) == cudaSuccess)
        printf("KH_PROBE func binary_version=%d ptx_version=%d regs=%d\n", fa.binaryVersion, fa.ptxVersion, fa.numRegs);
    int* d = nullptr;
    int h[6] = {-2, -2, -2, -2, -2, -2};
    if (cudaMalloc(&d, sizeof(h)) == cudaSuccess) {
        arch_kernel<<<1, 128>>>(d);
        cudaError_t e = cudaDeviceSynchronize();
        cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
        cudaFree(d);
        printf("KH_PROBE kernel status=%s cuda_arch=%d feat_sm90_all=%d arch_specific=%d family_specific=%d "
               "wgmma_fence_ran=%d\n", cudaGetErrorName(e), h[0], h[1], h[2], h[3], h[4]);
    }
    cudaGetLastError();
    fflush(stdout);
}
}  // namespace kh_probe
// ---- end KH_ARCH_PROBE ----
'''

ENTRY = re.compile(r'extern\s+"C"\s+void\s+solution\s*\(')


def _params(source: str, start: int) -> tuple[str, int]:
    depth, i = 0, start
    while i < len(source):
        depth += {"(": 1, ")": -1}.get(source[i], 0)
        if depth == 0:
            return source[start + 1:i], i
        i += 1
    raise ValueError("unbalanced solution(...) signature")


def _names(params: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in params:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip() and cur.strip() != "void":
        parts.append(cur)
    names = []
    for p in parts:
        p = p.split("=")[0]
        m = re.search(r"([A-Za-z_]\w*)\s*(\[[^\]]*\])*\s*$", p.strip())
        if not m:
            raise ValueError(f"cannot name parameter: {p.strip()!r}")
        names.append(m.group(1))
    return names


def inject(source: str) -> str:
    """Return `source` with the arch probe wrapped around its single extern "C" solution."""
    matches = list(ENTRY.finditer(source))
    if len(matches) != 1:
        raise ValueError('expected exactly one extern "C" void solution(...)')
    m = matches[0]
    params, close = _params(source, m.end() - 1)
    names = _names(params)
    body = source[:m.start()] + "static void kh_probe_inner_solution(" + source[m.end():]
    wrapper = (f'\nextern "C" void solution({params}) {{\n    kh_probe::report_once();\n'
               f'    kh_probe_inner_solution({", ".join(names)});\n}}\n')
    return PROBE + body + wrapper


def parse(stdout: str) -> dict:
    report = {}
    for line in stdout.splitlines():
        m = re.match(r"\s*KH_PROBE (\w+) (.*)", line)
        if not m:
            continue
        fields = {k: (v1 if v1 else v2) for k, v1, v2 in re.findall(r'(\w+)=(?:"([^"]*)"|(\S+))', m.group(2))}
        report[m.group(1)] = fields | {"raw": line.strip()}
    return report


def facts(report: dict, *, contest: str, problem: str) -> list[dict]:
    """Knowledge entries certified (or refuted) by this probe report."""
    when = time.strftime("%Y-%m-%d")
    k, host, dev, fn = (report.get(x, {}) for x in ("kernel", "host", "device", "func"))
    evidence = [r["raw"] for r in (host, dev, fn, k) if r.get("raw")]
    base = dict(probe="harness/probe (arch)", certified_at=when, scope=f"{contest}/{problem}", evidence=evidence)
    if not k:
        return [dict(base, id="platform.probe_ran", status="refuted",
                     statement="probe report missing from Run stdout (stdout not shown, or the Run failed before solution())")]
    feat = k.get("feat_sm90_all") == "1"
    out = [
        dict(base, id="platform.sm90a_feature_in_running_code", status="certified" if feat else "refuted",
             statement=("平台编译产物在 H20 上运行时 __CUDA_ARCH_FEAT_SM90_ALL 已定义：guard 内的 wgmma/setmaxnreg 会执行。"
                        if feat else
                        "平台运行的代码没有 sm_90a 特性：guard 内的 wgmma/setmaxnreg 会被跳过，结果会算错。"
                        "不要依赖 wgmma；用 mma.sync (sm_80+) 或 CuTe DSL 路径。")),
        dict(base, id="platform.wgmma_executes", status="certified" if k.get("wgmma_fence_ran") == "1" else "refuted",
             statement="guarded wgmma.fence 在平台上实际执行且未出错" if k.get("wgmma_fence_ran") == "1"
             else "guarded wgmma.fence 未执行"),
        dict(base, id="platform.cuda_arch", status="certified", statement=f"运行代码的 __CUDA_ARCH__ = {k.get('cuda_arch')}，"
             f"__CUDA_ARCH_SPECIFIC__ = {k.get('arch_specific')}，kernel 状态 {k.get('status')}"),
    ]
    if host:
        out.append(dict(base, id="platform.nvcc", status="certified",
                        statement=f"平台 nvcc {host.get('nvcc')}，__CUDA_ARCH_LIST__={host.get('arch_list')}，C++ {host.get('cplusplus')}"))
    if dev:
        out.append(dict(base, id="platform.device", status="certified",
                        statement=f"{dev.get('name')} cc {dev.get('cc')}，{dev.get('sms')} SM，runtime {dev.get('runtime')}，driver {dev.get('driver')}"))
    if fn:
        out.append(dict(base, id="platform.binary", status="certified",
                        statement=f"cudaFuncGetAttributes: binaryVersion {fn.get('binary_version')}，ptxVersion {fn.get('ptx_version')}"))
    return out


def merge(path: Path, new: list[dict]) -> list[dict]:
    """Upsert by id; the previous entry is kept under `history` so a refutation never erases evidence."""
    old = json.loads(path.read_text()) if path.is_file() else []
    by_id = {f["id"]: f for f in old}
    for f in new:
        if f["id"] in by_id:
            f = dict(f, history=(by_id[f["id"]].get("history", []) + [{k: v for k, v in by_id[f["id"]].items()
                                                                        if k != "history"}])[-5:])
        by_id[f["id"]] = f
    merged = sorted(by_id.values(), key=lambda f: f["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=1) + "\n")
    return merged
