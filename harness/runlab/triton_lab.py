# Run 实验室模板（Triton）——只用于平台 "Run"，绝不用于 Submit。
#
# 平台对 Python 系提交的硬约束（Tensara 源码逐字检查，注释和字符串也算）：
#   源码任何位置都不能出现 "torch" 加点号或 "import" 加空格加 "torch"。
#   因此本文件不导入那个库，也不在注释里写出它的模块名。
#   张量由平台传入；本模板不调用任何张量方法，只把它们传给 Triton kernel。
#
# 不计时：Python 系解禁止使用 PyTorch 操作，而 Triton 的计时工具和张量分配都依赖它。
#   本模板只打印编译属性（寄存器、溢出、共享内存）；性能测量用 cuda_lab.cu。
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


def run_lab(A, W, b, C, Bsz, N, M):
    """只在平台传入的 sample 张量上编译并运行每个变体，打印编译属性。
    不分配内存、不计时、不调用任何框架张量方法（赛规禁止 Python 解使用 PyTorch 操作）。
    性能测量请用 cuda_lab.cu（CUDA C++ 可自行 cudaMalloc + cudaEvent 计时）。"""
    t0 = time.time()
    for vname, cfg in VARIANTS:
        try:
            k = launch(cfg, A, W, b, C, Bsz, N, M)
            print(f"LAB_ATTR variant={vname} regs={getattr(k, 'n_regs', -1)} "
                  f"spills={getattr(k, 'n_spills', -1)} "
                  f"smem={getattr(getattr(k, 'metadata', None), 'shared', -1)} "
                  f"num_warps={cfg['num_warps']} num_stages={cfg['num_stages']}", flush=True)
        except Exception as e:
            print(f"LAB_ERROR variant={vname} shape=sample msg={type(e).__name__}:{str(e)[:120]!r}", flush=True)
    print(f"LAB_DONE elapsed_s={time.time() - t0:.1f}", flush=True)


_lab_done = False


def solution(A, W, b, C, B, N, M):
    global _lab_done
    if RUNLAB_ENABLE and not _lab_done:
        _lab_done = True
        run_lab(A, W, b, C, B, N, M)
    launch(VARIANTS[PRODUCTION][1], A, W, b, C, B, N, M)
