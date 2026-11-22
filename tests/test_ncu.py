from harness.profile.ncu_summary import aggregate, classify, parse_csv, summarize

CSV = '''==PROF== Connected to process 1
"ID","Kernel Name","gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","smsp__warp_issue_stalled_barrier_per_warp_active.pct","launch__registers_per_thread"
"","","nsecond","%","%","%","%","register/thread"
"0","gemm_kernel(float const*, float*)","200,000","35.0","82.0","61.0","9.0","128"
"1","gemm_kernel(float const*, float*)","100,000","38.0","80.0","55.0","10.0","128"
"2","split_kernel(float const*)","20,000","10.0","90.0","20.0","1.0","32"
'''


def test_parse_and_aggregate():
    ks = aggregate(parse_csv(CSV))
    assert [k["kernel"].split("(")[0] for k in ks] == ["gemm_kernel", "split_kernel"]
    g = ks[0]["metrics"]
    assert abs(g["gpu__time_duration.sum"] - 300.0) < 1e-6          # 200+100 μs
    assert abs(g["sm__throughput.avg.pct_of_peak_sustained_elapsed"] - 36.0) < 1e-6  # 时间加权
    assert classify(g) == "memory"


def test_summary_is_compact():
    s = summarize(aggregate(parse_csv(CSV)))
    assert "long_scoreboard" in s and "类别=memory" in s
    assert len(s.splitlines()) <= 20
