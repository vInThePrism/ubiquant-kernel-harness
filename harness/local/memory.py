"""Measure traced device allocations for one candidate/case in a fresh process."""
import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile


def summarize(db):
    ranges = db.execute("""select start,end from NVTX_EVENTS left join StringIds on StringIds.id=textId
                           where coalesce(text,value)='harness_workspace' and end is not null""").fetchall()
    if len(ranges) != 1:
        raise ValueError("expected exactly one candidate preparation/launch range")
    start, end = ranges[0]
    rows = db.execute("""select m.start,m.globalPid,m.deviceId,m.contextId,m.address,m.bytes,k.label,o.label
                         from CUDA_GPU_MEMORY_USAGE_EVENTS m
                         join ENUM_CUDA_MEM_KIND k on k.id=m.memKind
                         join ENUM_CUDA_DEV_MEM_EVENT_OPER o on o.id=m.memoryOperationType order by m.start,m.rowid""")
    live, total, peak, workspace, baseline = {}, 0, 0, 0, None
    devices = set()
    for ts, pid, gpu, ctx, addr, size, kind, op in rows:
        if kind.lower() not in ("device", "managed"):
            continue
        devices.add((pid, gpu))
        if ts >= start and baseline is None:
            baseline = total
        key = (ctx, addr)
        if op.lower() in ("allocation", "alloc", "allocate"):
            if key in live:
                raise ValueError("overlapping allocation events")
            live[key] = size
            total += size
        elif op.lower() in ("release", "free", "deallocation"):
            if key not in live:
                raise ValueError("incomplete allocation lifetime")
            total -= live.pop(key)
        else:
            raise ValueError(f"unknown memory operation {op}")
        peak = max(peak, total)
        if start <= ts <= end:
            workspace = max(workspace, total-baseline)
    if len(devices) != 1 or not peak:
        raise ValueError("expected device-memory events for one process and GPU")
    return dict(traced_process_peak_bytes=peak, candidate_incremental_peak_bytes=workspace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", required=True, type=Path)
    p.add_argument("--case-index", type=int, required=True)
    p.add_argument("--problem", required=True)
    a = p.parse_args()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "candidate"
            for cmd in [
                ["nsys","profile","--trace=cuda,nvtx","--cuda-memory-usage=true","-o",str(stem),
                 sys.executable,"-m","harness.local","once","--file",str(a.file.resolve()),"--problem",a.problem,
                 "--case-index",str(a.case_index)],
                ["nsys","export","--type=sqlite","--output",str(stem.with_suffix(".sqlite")),str(stem.with_suffix(".nsys-rep"))]]:
                proc = subprocess.run(cmd, capture_output=True,text=True,timeout=300)
                if proc.returncode:
                    raise ValueError((proc.stderr or proc.stdout)[-600:])
            with sqlite3.connect(stem.with_suffix(".sqlite")) as db:
                print(json.dumps({"status":"collected", **summarize(db)}))
    except (OSError, ValueError, sqlite3.Error, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"status":"unavailable","reason":str(exc)}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
