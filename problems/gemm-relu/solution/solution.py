import cutlass
import cutlass.cute as cute


@cute.kernel
def gemm_relu(a: cute.Tensor, w: cute.Tensor, bias: cute.Tensor, c: cute.Tensor,
              rows: cutlass.Int32, depth: cutlass.Int32, cols: cutlass.Int32):
    tx, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    row = by
    col = bx * 128 + tx
    if row < rows and col < cols:
        value = cutlass.Float32(0)
        for k in range(depth):
            value = value + a[row, k] * w[col, k]
        value = value + bias[col]
        c[row, col] = cute.arch.fmax(value, cutlass.Float32(0))


@cute.jit
def solution(a: cute.Tensor, w: cute.Tensor, bias: cute.Tensor, c: cute.Tensor,
             rows: cutlass.Int32, depth: cutlass.Int32, cols: cutlass.Int32):
    gemm_relu(a, w, bias, c, rows, depth, cols).launch(
        grid=[(cols + 127) // 128, rows, 1], block=[128, 1, 1]
    )
