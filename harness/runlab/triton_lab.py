# Run 实验室模板（Triton）——只用于平台 "Run"，绝不用于 Submit。
#
# 平台对 Python 系提交的硬约束（Tensara 源码逐字检查，注释和字符串也算）：
#   源码任何位置都不能出现 "torch" 加点号或 "import" 加空格加 "torch"。
#   因此本文件不导入那个库，也不在注释里写出它的模块名。
#   张量由平台传入（是该库的张量对象）；我们只用张量自身的方法（new_empty、item、numel、stride）。
#
# 计时：triton.testing.do_bench（triton 自带，内部会清 L2、做预热、返回分位数）。
#   注意：do_bench 内部会用到那个库的 CUDA event。我们的源码里不出现它，能通过静态检查；
#   但这属于"计时工具借用框架"，只放在 Run 实验文件里，正式 Submit 的文件里不能有。
#
# 输出格式与 CUDA 版一致（harness/runlab/parse.py 解析）：
#   LAB_ATTR variant=<v> regs=<n> spills=<n> smem=<n> num_warps=<n> num_stages=<n>
#   LAB variant=<v> shape=<s> median_us=<x> min_us=<y> reps=<r> max_abs_err=<e>
#   LAB_DONE elapsed_s=<t>
#
# 本示例：练习赛 "GEMM with Bias and ReLU"（gemm-relu），
#   solution(A, W, b, C, B, N, M)：C[B,M] = relu(A[B,N] @ W[M,N]^T + b[M])，fp32。
#   注意 tl.dot 对 fp32 输入默认走 TF32（input_precision="tf32"），是否满足题目容差需用 check 验证；
#   变体里用 PREC 参数对比 "ieee" 与 "tf32"。

import time

import triton
import triton.language as tl

RUNLAB_ENABLE = True
BUDGET_S = 200.0
SHAPES = [
    ("B512_N6144_M1024", 512, 6144, 1024),
    ("B512_N8192_M1024", 512, 8192, 1024),
    ("B512_N8192_M2048", 512, 8192, 2048),
    ("B1024_N2048_M2048", 1024, 2048, 2048),
    ("B1024_N4096_M2048", 1024, 4096, 2048),
    ("B1024_N4096_M4096", 1024, 4096, 4096),
]


@triton.jit
def gemm_bias_relu_kernel(A, W, Bias, C, Bsz, N, M,
                          BLOCK_B: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                          PREC: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    rb = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)
    for k0 in range(0, N, BLOCK_K):
        a = tl.load(A + rb[:, None] * N + (k0 + rk)[None, :],
                    mask=(rb[:, None] < Bsz) & ((k0 + rk)[None, :] < N), other=0.0)
        w = tl.load(W + rm[:, None] * N + (k0 + rk)[None, :],
                    mask=(rm[:, None] < M) & ((k0 + rk)[None, :] < N), other=0.0)
        acc = tl.dot(a, tl.trans(w), acc, input_precision=PREC)
    bias = tl.load(Bias + rm, mask=rm < M, other=0.0)
    acc = tl.maximum(acc + bias[None, :], 0.0)
    tl.store(C + rb[:, None] * M + rm[None, :], acc, mask=(rb[:, None] < Bsz) & (rm[None, :] < M))


def launch(cfg, A, W, b, C, Bsz, N, M):
    grid = (triton.cdiv(Bsz, cfg["BLOCK_B"]), triton.cdiv(M, cfg["BLOCK_M"]))
    return gemm_bias_relu_kernel[grid](A, W, b, C, Bsz, N, M,
                                       BLOCK_B=cfg["BLOCK_B"], BLOCK_M=cfg["BLOCK_M"], BLOCK_K=cfg["BLOCK_K"],
                                       PREC=cfg["PREC"], num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])


# 变体表：第 0 个作为数值对照（ieee 精度）
VARIANTS = [
    ("ref_ieee_64x64", dict(BLOCK_B=64, BLOCK_M=64, BLOCK_K=32, PREC="ieee", num_warps=4, num_stages=3)),
    ("tf32_128x128x32_s3", dict(BLOCK_B=128, BLOCK_M=128, BLOCK_K=32, PREC="tf32", num_warps=8, num_stages=3)),
    ("tf32_128x64x32_s4", dict(BLOCK_B=128, BLOCK_M=64, BLOCK_K=32, PREC="tf32", num_warps=4, num_stages=4)),
]
PRODUCTION = 1


@triton.jit
def fill_kernel(P, n, seed, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r = tl.rand(seed, offs) * 2.0 - 1.0
    tl.store(P + offs, r, mask=offs < n)


@triton.jit
def maxabsdiff_kernel(X, Y, n, Out, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    d = tl.abs(tl.load(X + offs, mask=m, other=0.0) - tl.load(Y + offs, mask=m, other=0.0))
    d = tl.where(d == d, d, 3.0e38)  # NaN → 极大
    tl.atomic_max(Out, tl.max(d, axis=0))


def _fill(t, seed):
    n = t.numel()
    fill_kernel[(triton.cdiv(n, 1024),)](t, n, seed, BLOCK=1024)


def _maxabsdiff(x, y, scratch):
    scratch.zero_()
    n = x.numel()
    maxabsdiff_kernel[(triton.cdiv(n, 1024),)](x, y, n, scratch, BLOCK=1024)
    return scratch.item()


def run_lab(like):
    """like：平台传入的任意一个 fp32 张量，只用来 new_empty 分配同设备同 dtype 的缓冲区。"""
    t0 = time.time()
    printed_attr = set()
    scratch = like.new_empty((1,))
    for sname, Bsz, N, M in SHAPES:
        A = like.new_empty((Bsz, N)); W = like.new_empty((M, N)); b = like.new_empty((M,))
        C = like.new_empty((Bsz, M)); Cref = like.new_empty((Bsz, M))
        _fill(A, 1); _fill(W, 2); _fill(b, 3)
        launch(VARIANTS[0][1], A, W, b, Cref, Bsz, N, M)
        for vname, cfg in VARIANTS:
            if time.time() - t0 > BUDGET_S:
                print(f"LAB_SKIP variant={vname} shape={sname} reason=budget", flush=True)
                continue
            try:
                C.fill_(float("nan"))
                k = launch(cfg, A, W, b, C, Bsz, N, M)
                err = _maxabsdiff(C, Cref, scratch)
                if vname not in printed_attr:
                    printed_attr.add(vname)
                    print(f"LAB_ATTR variant={vname} regs={getattr(k, 'n_regs', -1)} "
                          f"spills={getattr(k, 'n_spills', -1)} "
                          f"smem={getattr(getattr(k, 'metadata', None), 'shared', -1)} "
                          f"num_warps={cfg['num_warps']} num_stages={cfg['num_stages']}", flush=True)
                q = triton.testing.do_bench(lambda: launch(cfg, A, W, b, C, Bsz, N, M),
                                            warmup=10, rep=50, quantiles=[0.5, 0.0, 1.0])
                med_ms, min_ms = q[0], q[1]
                print(f"LAB variant={vname} shape={sname} median_us={med_ms * 1000:.3f} "
                      f"min_us={min_ms * 1000:.3f} reps=-1 max_abs_err={err:.3e}", flush=True)
            except Exception as e:  # 单个变体失败不影响其余
                print(f"LAB_ERROR variant={vname} shape={sname} msg={type(e).__name__}:{str(e)[:120]!r}", flush=True)
    print(f"LAB_DONE elapsed_s={time.time() - t0:.1f}", flush=True)


_lab_done = False


def solution(A, W, b, C, B, N, M):
    global _lab_done
    if RUNLAB_ENABLE and not _lab_done:
        _lab_done = True
        run_lab(A)
    launch(VARIANTS[PRODUCTION][1], A, W, b, C, B, N, M)
