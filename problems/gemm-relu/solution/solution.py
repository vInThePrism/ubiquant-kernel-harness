# @schedule
# {
#   "version": 1,
#   "algorithm": {"family": "fused-gemm-bias-relu", "partition": "one CTA per output tile", "inputs": ["A", "W", "bias"], "steps": [{"op": "contract", "reads": ["A", "W"], "result": "acc"}, {"op": "map", "reads": ["acc", "bias"], "result": "biased"}, {"op": "map", "reads": ["biased"], "result": "out"}], "outputs": ["out"]},
#   "tile": [1, 128, 1],
#   "block": [128, 1, 1],
#   "roles": {"workers": 4},
#   "buffers": {},
#   "edges": []
# }
# @parameters
KH_TILE_M = 1
KH_TILE_N = 128
KH_TILE_K = 1
KH_BLOCK_X = 128
KH_BLOCK_Y = 1
KH_BLOCK_Z = 1
# @end-schedule

import cutlass
import cutlass.cute as cute


if (KH_TILE_M, KH_TILE_N, KH_TILE_K) != (1, KH_BLOCK_X, 1) or (KH_BLOCK_Y, KH_BLOCK_Z) != (1, 1):
    raise ValueError("one output per lane requires a matching one-dimensional CTA and tile")


@cute.kernel
def gemm_relu(a: cute.Tensor, w: cute.Tensor, bias: cute.Tensor, c: cute.Tensor,
              rows: cutlass.Int32, depth: cutlass.Int32, cols: cutlass.Int32):
    tx, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    row = by
    col = bx * KH_TILE_N + tx
    if row < rows and col < cols:
        value = cutlass.Float32(0)
        for k in range(depth):
            value = value + a[row, k] * w[col, k]
        # @region epilogue
        value = value + bias[col]
        c[row, col] = cute.arch.fmax(value, cutlass.Float32(0))
        # @end-region epilogue


@cute.jit
def solution(a: cute.Tensor, w: cute.Tensor, bias: cute.Tensor, c: cute.Tensor,
             rows: cutlass.Int32, depth: cutlass.Int32, cols: cutlass.Int32):
    gemm_relu(a, w, bias, c, rows, depth, cols).launch(
        grid=[(cols + KH_TILE_N - 1) // KH_TILE_N, rows, 1], block=[KH_BLOCK_X, 1, 1]
    )
