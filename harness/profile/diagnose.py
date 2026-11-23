"""Produce falsifiable experiments from counters of a single launch.

Thresholds prioritize follow-up measurements. They are heuristics, never proof
of a bottleneck or of execution of an individual instruction.
"""
from .ncu_summary import STALL_PREFIX, classify


def hypotheses(metrics):
    m = metrics
    results = []

    def suggest(keys, hypothesis, alternative, experiment):
        results.append({"observed": {k: m[k] for k in keys if k in m}, "hypothesis": hypothesis,
                        "alternative": alternative, "experiment": experiment})

    waves = "launch__waves_per_multiprocessor"
    dram = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
    long_wait = STALL_PREFIX + "long_scoreboard_per_warp_active.pct"
    barrier = STALL_PREFIX + "barrier_per_warp_active.pct"
    tensor = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
    occ = "sm__warps_active.avg.pct_of_peak_sustained_active"
    conflicts = "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"
    if waves in m and 0 < m[waves] < 1:
        suggest([waves, "launch__grid_size", occ], "Grid may leave SMs idle", "A small grid may already saturate bandwidth",
                "Split the output tile and compare waves, DRAM utilization and case time including reduction")
    if m.get(long_wait, 0) >= 25:
        suggest([long_wait, dram, occ], "Consumer warps may wait for dependent loads", "Low residency or scattered accesses can cause the same stall",
                "Change prefetch distance alone. Compare long-scoreboard stalls, registers and time")
    if m.get(barrier, 0) >= 20:
        suggest([barrier, waves], "Producer and consumer arrival times may be imbalanced", "Uneven tail work can delay arrival",
                "Compare a full tile and a tail case at the same stage count before changing warp roles")
    if m.get(dram, 0) >= 70:
        suggest([dram, "dram__bytes_read.sum", "dram__bytes_write.sum"], "HBM traffic may dominate",
                "Cache behavior or overfetch may inflate traffic", "Hold arithmetic fixed and compare DRAM bytes, L2 hit rate and time after a reuse change")
    if m.get(tensor, 0) >= 60:
        suggest([tensor], "Tensor pipeline is busy", "Padding may consume tensor cycles without useful output",
                "Compare useful FLOPs and edge-tile efficiency. Inspect binary opcodes separately")
    if m.get(conflicts, 0) > 0:
        suggest([conflicts], "Shared-memory bank conflicts may cost cycles", "A high absolute count may simply reflect many accesses",
                "Change shared layout only and compare conflicts and time for this launch")
    if occ in m and m[occ] < 40:
        suggest([occ, "launch__registers_per_thread", "launch__shared_mem_per_block_allocated", waves],
                "Per-CTA resources may limit residency", "A small grid can also leave warps inactive",
                "Vary stage count by one and compare occupancy limits, ptxas spills and case time")
    return results


def report(launches):
    if not launches or any(row["metrics"].get("gpu__time_duration.sum", 0) <= 0 for row in launches):
        raise ValueError("no valid positive per-launch durations")
    return {"status": "collected", "duration_unit": "us", "launches": [
        {**row, "class": classify(row["metrics"]), "hypotheses": hypotheses(row["metrics"])} for row in launches]}
