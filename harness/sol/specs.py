"""GPU 规格表。

H20 的 SM 数、时钟、显存带宽、L2 为 2026-11-21 在官方平台 Run 中实测（见 docs/knowledge/h20-hopper.md）。
tensor/FP32 峰值为【暂定值，未核实】——TODO：对照 NVIDIA 官方 H20 规格表核实后去掉 provisional 标记。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GPUSpec:
    name: str
    sms: int
    sm_clock_ghz: float
    dram_bw_tbs: float          # 理论峰值 TB/s
    l2_bytes: int
    peak_tflops: dict[str, float] = field(default_factory=dict)  # 稠密峰值，按计算精度
    provisional: tuple[str, ...] = ()                             # 未核实的字段

    def peak(self, dtype: str) -> float:
        return self.peak_tflops[dtype]


H20 = GPUSpec(
    name="NVIDIA H20",
    sms=78,
    sm_clock_ghz=1.98,
    dram_bw_tbs=2 * 2.619e9 * 6144 / 8 / 1e12,   # ≈ 4.023 TB/s（实测时钟与位宽推算）
    l2_bytes=62_914_560,
    peak_tflops={"fp32": 44.0, "tf32": 74.0, "bf16": 148.0, "fp16": 148.0, "fp8": 296.0},
    provisional=("peak_tflops",),
)

SPECS = {"h20": H20}
