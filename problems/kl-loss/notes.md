Elementwise FP32 KL divergence on contiguous 1D inputs.
Clamp each log input to at least 1e-10. Multiply the log difference
by the clamped target. Write zero when the original target is zero.
Benchmark: N=1048576, 4194304, 16777216, 67108864, plus sparse targets.
