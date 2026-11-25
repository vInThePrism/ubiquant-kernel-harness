/*
Matrix power with a BF16x3 tensor-core GEMM.

The ldmatrix / mma.sync warp-subtile organization and the cp.async multistage
structure follow Bruce-Lee-LY/cuda_hgemm (src/mma/mma_async_stage3.cu).
Earlier generations of this file were adapted from siboehm/SGEMM_CUDA
(commit 5a7dcc513d951ba764d51bc9d587b3163f3a894d).

MIT License

Copyright (c) 2023 Simon Boehm
Copyright (c) 2023 Bruce-Lee-LY

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

// Pre-split operands + cp.async multistage pipeline.
// Every GEMM operand lives in global memory as zero-padded bf16 planes
// (hi = bf16_rn(x), lo = bf16_rn(x - hi)) of side P = roundup(size, 128),
// stored both row-major (X) and transposed (X^T). The input is split once per
// call; every non-final GEMM writes its result directly in split form (both
// orientations) from the epilogue, the final GEMM writes FP32.
//
// Main path (sm_90a image): each matrix X is scaled by an exact power of two
// 2^e (max|X|*2^e in [128,256)), hi = fp16_rn, the cross terms
// hiA*loB + loA*hiB run as ONE e4m3 GEMM over concatenated 128-byte K blocks
// ([hi8|lo8] rows of A against [lo8|hi8] rows of B^T, lo scaled by 2^11).
// Per k-tile: 4 wgmma m64n64k16 f16 (hi*hi) + 4 wgmma m64n64k32 e4m3 (cross),
// two FP32 accumulators; tensor time is 2 BF16-equivalent units instead of 3.
// Non-final GEMMs write FP32 + max|C|; a split kernel rebuilds the planes.
// Tiles are staged with 16-byte cp.async by all threads into a STAGES-slot ring.
// Fallback (image without sm_90a features, detected once at run time): the
// previous ldmatrix + mma.sync kernel on the row-major planes.
// Schedule below describes the large-grid sm_90a variant. The small-grid
// variant has the same tile/storage but cp.async pending_groups=1 and
// INFLIGHT=0; the mma.sync fallback retains its separate TileCfg layout.
// @schedule
// {
//   "version": 1,
//   "algorithm": {
//     "family": "Matrix power by left-to-right binary powering with scaled FP16-hi plus E4M3-cross tensor-core GEMM",
//     "partition": "Each GEMM CTA owns a 64x64 output tile of the padded matrix; K tiles accumulate in order; large grids keep one WGMMA group in flight",
//     "inputs": ["input", "exponent", "size"],
//     "steps": [
//       {"op": "dispatch", "reads": ["input", "exponent", "size"], "result": "split_operands"},
//       {"op": "gather", "reads": ["split_operands"], "result": "shared_tiles"},
//       {"op": "contract", "reads": ["shared_tiles"], "result": "fp32_accumulators"},
//       {"op": "scatter", "reads": ["fp32_accumulators"], "result": "output"}
//     ],
//     "outputs": ["output"]
//   },
//   "tile": [64, 64, 64],
//   "block": [128, 1, 1],
//   "roles": {"compute": 4},
//   "buffers": {
//     "As": {"slots": 3, "bytes_per_slot": 16384, "copy": "cp_async", "completion": {"kind": "wait_group", "pending_groups": 0}, "writer": "compute", "readers": ["compute"]},
//     "Bs": {"slots": 3, "bytes_per_slot": 16384, "copy": "cp_async", "completion": {"kind": "wait_group", "pending_groups": 0}, "writer": "compute", "readers": ["compute"]}
//   },
//   "edges": [
//     {"buffer": "As", "kind": "ready", "src": "compute", "dst": "compute", "scope": "cta"},
//     {"buffer": "As", "kind": "reuse", "src": "compute", "dst": "compute", "scope": "cta"},
//     {"buffer": "Bs", "kind": "ready", "src": "compute", "dst": "compute", "scope": "cta"},
//     {"buffer": "Bs", "kind": "reuse", "src": "compute", "dst": "compute", "scope": "cta"}
//   ]
// }
// @parameters
constexpr int KH_TILE_M = 64;
constexpr int KH_TILE_N = 64;
constexpr int KH_TILE_K = 64;
constexpr int KH_BLOCK_X = 128;
constexpr int KH_BLOCK_Y = 1;
constexpr int KH_BLOCK_Z = 1;
constexpr int KH_SLOTS_AS = 3;
constexpr int KH_BYTES_AS = 16384;
constexpr int KH_SLOTS_BS = 3;
constexpr int KH_BYTES_BS = 16384;
// @end-schedule

namespace {
typedef __nv_bfloat16 bf16;

constexpr int TC_BN = 64;            // CTA columns: two warps x 32
constexpr int TC_BK = 32;            // K per stage: two k16 MMA steps
constexpr int TC_AST = TC_BK + 8;    // A row stride (bf16): 80 B, ldmatrix conflict-free
constexpr int TC_BST = TC_BN + 8;    // B row stride (bf16): 144 B, ldmatrix conflict-free
constexpr int TC_THREADS = 128;
constexpr int TC_STAGES = 3;
constexpr size_t PAD = 128;          // padded side multiple (covers BM, BN, BK)
// Use the 128-row tile only when it still yields >= 2 CTAs per SM (78 SMs).
constexpr size_t TC_LARGE_TILE_MIN_CTAS = 2 * 78;

template <int MI>
struct TileCfg {
  static constexpr int BM = 32 * MI;
  static constexpr int A_ELEMS = BM * TC_AST;          // one plane, one stage
  static constexpr int B_ELEMS = TC_BK * TC_BST;
  static constexpr int STAGE_ELEMS = 2 * A_ELEMS + 2 * B_ELEMS;
  static constexpr int SMEM_BYTES = TC_STAGES * STAGE_ELEMS * 2;
};

// Split plane pair: hi at p, lo at p + P*P.
struct Split {
  bf16* hi;
  bf16* lo;
};

// Split matrix in both orientations: hi/lo row-major, hiT/loT transposed.
struct Quad {
  bf16* hi;
  bf16* lo;
  bf16* hiT;
  bf16* loT;
};

__device__ __forceinline__ void cpAsync16(void* smem, const void* gmem) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cpAsyncCommit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cpAsyncWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsmX4(unsigned (&r)[4], const bf16* p) {
  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldsmX2T(unsigned (&r)[2], const bf16* p) {
  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ void mmaBf16(float (&d)[4], const unsigned (&a)[4],
                                        const unsigned (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// hi = bf16_rn(x), lo = bf16_rn(x - hi), for a pair of adjacent values.
__device__ __forceinline__ void splitPair(float x0, float x1,
                                          __nv_bfloat162& h, __nv_bfloat162& l) {
  h = __floats2bfloat162_rn(x0, x1);
  const float2 f = __bfloat1622float2(h);
  l = __floats2bfloat162_rn(x0 - f.x, x1 - f.y);
}

// FP32 size x size input -> zero-padded P x P hi/lo planes in both
// orientations. One 32x32 tile per block of 32x8 threads; the transpose goes
// through shared memory so both the row-major and transposed writes coalesce.
constexpr int SPLIT_TILE = 32;
constexpr int SPLIT_ROWS = 8;
__global__ void __launch_bounds__(SPLIT_TILE * SPLIT_ROWS)
splitInput(const float* __restrict__ in, Quad out, size_t size, size_t P) {
  __shared__ bf16 th[SPLIT_TILE][SPLIT_TILE + 1];
  __shared__ bf16 tl[SPLIT_TILE][SPLIT_TILE + 1];
  const size_t r0 = size_t(blockIdx.y) * SPLIT_TILE;
  const size_t c0 = size_t(blockIdx.x) * SPLIT_TILE;
  const int tx = threadIdx.x, ty = threadIdx.y;
#pragma unroll
  for (int i = ty; i < SPLIT_TILE; i += SPLIT_ROWS) {
    const size_t r = r0 + i, c = c0 + tx;
    const float x = (r < size && c < size) ? in[r * size + c] : 0.f;
    const bf16 h = __float2bfloat16_rn(x);
    const bf16 l = __float2bfloat16_rn(x - __bfloat162float(h));
    out.hi[r * P + c] = h;
    out.lo[r * P + c] = l;
    th[i][tx] = h;
    tl[i][tx] = l;
  }
  __syncthreads();
#pragma unroll
  for (int i = ty; i < SPLIT_TILE; i += SPLIT_ROWS) {
    // X^T[c0 + i][r0 + tx] = X[r0 + tx][c0 + i]
    const size_t g = (c0 + i) * P + r0 + tx;
    out.hiT[g] = th[tx][i];
    out.loT[g] = tl[tx][i];
  }
}

// Set to 1 only in an image compiled with the sm_90a feature set; the host
// reads it once to decide whether the wgmma kernel has a real body.
__global__ void probeWgmma(int* flag) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  *flag = 1;
#else
  *flag = 0;
#endif
}

// ---------------------------------------------------------------------------
// sm_90a wgmma GEMM. CTA = WG warpgroups x 64 rows, 64 columns, K step 64.
// Shared tiles are rows of 64 bf16 (128 B) in the canonical 128B-swizzle
// K-major layout: 16-byte chunk c of row r lives at r*128 + ((c ^ (r&7))*16),
// with every tile 1024-byte aligned. Descriptor: LBO=16 B (unused when
// swizzled), SBO=1024 B between 8-row groups, swizzle mode 1 (128B).
// ---------------------------------------------------------------------------
constexpr int WG_BN = 64;
constexpr int WG_BK = 64;
constexpr int WG_ROW_BYTES = WG_BK * 2;  // 128 B per tile row

template <int WG, int STAGES>
struct WgCfg {
  static constexpr int BM = 64 * WG;
  static constexpr int THREADS = 128 * WG;
  static constexpr int A_BYTES = BM * WG_ROW_BYTES;       // one plane
  static constexpr int B_BYTES = WG_BN * WG_ROW_BYTES;    // one plane
  static constexpr int STAGE_BYTES = 2 * A_BYTES + 2 * B_BYTES;
  static constexpr int SMEM_BYTES = STAGES * STAGE_BYTES + 1024;  // + align slack
  static_assert(A_BYTES % 1024 == 0 && B_BYTES % 1024 == 0, "1024B-aligned tiles");
  static_assert((BM * 8) % THREADS == 0 && (WG_BN * 8) % THREADS == 0, "chunk split");
};

// Operand of the sm_90a path, all planes P rows x 2P bytes:
//   h  : fp16 hi = fp16_rn(x*2^e), row-major
//   x  : e4m3 cross plane, row-major; per 64-wide K block 128 bytes
//        [hi8(64) | lo8(64)], hi8 = e4m3(hi), lo8 = e4m3((x*2^e - hi) * 2^11)
//   hT : fp16 hi of X^T
//   xT : e4m3 cross plane of X^T, per block [lo8(64) | hi8(64)]
// so a dot product of an x row with an xT row over a 128-byte block is
// sum(hiA*loB + loA*hiB) * 2^11. mx: max |X| (float bits), defines e.
struct Mat {
  unsigned char* h;
  unsigned char* x;
  unsigned char* hT;
  unsigned char* xT;
  unsigned int* mx;
};

constexpr float LO_SCALE = 2048.f;          // 2^11
constexpr float LO_INV = 1.f / 2048.f;

// Power-of-two exponent e with max|X| * 2^e in [128, 256): fp16 hi stays far
// from overflow and hi (<256) and lo*2^11 (<=128) fit e4m3 (max 448).
__device__ __forceinline__ int scaleExp(unsigned int bits) {
  if (bits == 0u || bits >= 0x7f800000u) return 0;
  int E;
  frexpf(__uint_as_float(bits), &E);
  return 8 - E;
}

__device__ __forceinline__ float warpMax(float m) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  return m;
}

__global__ void maxAbsKernel(const float* __restrict__ in, size_t count, unsigned int* mx) {
  float m = 0.f;
  const size_t stride = size_t(blockDim.x) * gridDim.x;
  const size_t t0 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t head = 0;
  if ((reinterpret_cast<uintptr_t>(in) & 15) == 0) {
    const size_t n4 = count / 4;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    for (size_t i = t0; i < n4; i += stride) {
      const float4 v = in4[i];
      m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    head = n4 * 4;
  }
  for (size_t i = head + t0; i < count; i += stride) m = fmaxf(m, fabsf(in[i]));
  m = warpMax(m);
  if ((threadIdx.x & 31) == 0) atomicMax(mx, __float_as_uint(m));
}

// FP32 src (valid x valid region, leading dim ld; zero outside) -> the four
// planes of out, scaled by 2^scaleExp(*out.mx). 32x32 tile per 32x8 block;
// the transpose goes through shared memory.
__global__ void __launch_bounds__(SPLIT_TILE * SPLIT_ROWS)
splitScaled(const float* __restrict__ src, size_t ld, size_t valid, size_t P, Mat out) {
  __shared__ unsigned short th[SPLIT_TILE][SPLIT_TILE + 1];
  __shared__ unsigned char tH8[SPLIT_TILE][SPLIT_TILE + 4];
  __shared__ unsigned char tL8[SPLIT_TILE][SPLIT_TILE + 4];
  const int e = scaleExp(*out.mx);
  const size_t RB = 2 * P;  // bytes per plane row
  const size_t r0 = size_t(blockIdx.y) * SPLIT_TILE;
  const size_t c0 = size_t(blockIdx.x) * SPLIT_TILE;
  const int tx = threadIdx.x, ty = threadIdx.y;
  __half* hp = reinterpret_cast<__half*>(out.h);
  unsigned short* hTp = reinterpret_cast<unsigned short*>(out.hT);
#pragma unroll
  for (int i = ty; i < SPLIT_TILE; i += SPLIT_ROWS) {
    const size_t r = r0 + i, c = c0 + tx;
    const float x = (r < valid && c < valid) ? src[r * ld + c] : 0.f;
    const float xs = ldexpf(x, e);
    const __half h = __float2half_rn(xs);
    const float hf = __half2float(h);
    const unsigned char h8 = __nv_cvt_float_to_fp8(hf, __NV_SATFINITE, __NV_E4M3);
    const unsigned char l8 =
        __nv_cvt_float_to_fp8((xs - hf) * LO_SCALE, __NV_SATFINITE, __NV_E4M3);
    hp[r * P + c] = h;
    unsigned char* xr = out.x + r * RB + (c >> 6) * 128 + (c & 63);
    xr[0] = h8;
    xr[64] = l8;
    th[i][tx] = __half_as_ushort(h);
    tH8[i][tx] = h8;
    tL8[i][tx] = l8;
  }
  __syncthreads();
#pragma unroll
  for (int i = ty; i < SPLIT_TILE; i += SPLIT_ROWS) {
    // X^T[c0 + i][r0 + tx] = X[r0 + tx][c0 + i]
    const size_t tr = c0 + i, tc = r0 + tx;
    hTp[tr * P + tc] = th[tx][i];
    unsigned char* xt = out.xT + tr * RB + (tc >> 6) * 128 + (tc & 63);
    xt[0] = tL8[tx][i];
    xt[64] = tH8[tx][i];
  }
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void cpAsync16s(uint32_t s, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(gmem));
}

__device__ __forceinline__ uint64_t wgDesc(uint32_t saddr) {
  uint64_t d = static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4);
  d |= static_cast<uint64_t>(16 >> 4) << 16;    // leading byte offset
  d |= static_cast<uint64_t>(1024 >> 4) << 32;  // stride byte offset
  d |= static_cast<uint64_t>(1) << 62;          // 128B swizzle
  return d;
}

__device__ __forceinline__ void wgFence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgCommit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgWait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

// D(64x64, FP32) += A(64x32 e4m3, K-major smem) * B(32x64, stored N x K
// K-major smem). Same 128B-swizzle descriptors: 32 bytes of K per step.
__device__ __forceinline__ void wgmmaE4m3(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, "
      " %8, %9, %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, %35, %36;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
        "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
        "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(1), "n"(1), "n"(1)
      : "memory");
}

// D(64x64, FP32) += A(64x16 fp16, K-major smem) * B(16x64, stored N x K K-major smem).
__device__ __forceinline__ void wgmmaF16(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, "
      " %8, %9, %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, %35, %36, %37, %38;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
        "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
        "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(1), "n"(1), "n"(1), "n"(0), "n"(0)
      : "memory");
}

// One stage: A rows [row0, row0+BM) and B^T rows [col0, col0+64), byte slice
// [kb, kb+128) of every plane row (K slice of 64 fp16 values, and the
// matching 128-byte e4m3 cross block), into the swizzled layout.
template <int WG, int STAGES>
__device__ __forceinline__ void wgLoadStage(uint32_t st, const Mat& a, const Mat& b,
                                            size_t RB, size_t row0, size_t col0, size_t kb) {
  using Cfg = WgCfg<WG, STAGES>;
  const int tid = threadIdx.x;
#pragma unroll
  for (int it = 0; it < (Cfg::BM * 8) / Cfg::THREADS; ++it) {
    const int v = tid + it * Cfg::THREADS;
    const int r = v >> 3, c = v & 7;
    const uint32_t s = uint32_t(r * WG_ROW_BYTES + ((c ^ (r & 7)) << 4));
    const size_t g = (row0 + r) * RB + kb + size_t(c) * 16;
    cpAsync16s(st + s, a.h + g);
    cpAsync16s(st + Cfg::A_BYTES + s, a.x + g);
  }
#pragma unroll
  for (int it = 0; it < (WG_BN * 8) / Cfg::THREADS; ++it) {
    const int v = tid + it * Cfg::THREADS;
    const int r = v >> 3, c = v & 7;
    const uint32_t s = uint32_t(r * WG_ROW_BYTES + ((c ^ (r & 7)) << 4));
    const size_t g = (col0 + r) * RB + kb + size_t(c) * 16;
    cpAsync16s(st + 2 * Cfg::A_BYTES + s, b.hT + g);
    cpAsync16s(st + 2 * Cfg::A_BYTES + Cfg::B_BYTES + s, b.xT + g);
  }
}
#endif  // __CUDA_ARCH_FEAT_SM90_ALL

// C = A * B. a: row-major planes (h, x) used; b: transposed planes (hT, xT).
// INFLIGHT = wgmma commit groups left pending at the end of a k-tile (0 or 1).
// With INFLIGHT = 1 the tensor pipe keeps executing k-tile kt while the
// warpgroups pass the barrier, issue the next prefetch and the k-tile kt+1
// wgmmas; the cp.async lookahead shrinks to STAGES-2 so the slot a prefetch
// overwrites, (kt-2)%STAGES, is already retired by every warpgroup.
// C = A*B -> FP32 out (leading dim ld, rows/cols < valid written), unscaled
// back to the true product. If maxOut is non-null, atomically folds max|C|
// over the written entries into it (used to scale C's split planes).
template <int WG, int STAGES, int INFLIGHT>
__global__ void __launch_bounds__(128 * WG, 1)
wgmmaGemm(Mat a, Mat b, float* cOut, size_t ld, size_t valid, unsigned int* maxOut,
          size_t P) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using Cfg = WgCfg<WG, STAGES>;
  extern __shared__ unsigned char wgSmem[];
  const uint32_t raw = static_cast<uint32_t>(__cvta_generic_to_shared(wgSmem));
  const uint32_t base = (raw + 1023u) & ~1023u;

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const size_t RB = 2 * P;
  const size_t row0 = size_t(blockIdx.y) * Cfg::BM;
  const size_t col0 = size_t(blockIdx.x) * WG_BN;
  const int KT = static_cast<int>(P / WG_BK);
  float dh[32], dx[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    dh[i] = 0.f;
    dx[i] = 0.f;
  }

  static_assert(INFLIGHT == 0 || INFLIGHT == 1, "INFLIGHT must be 0 or 1");
  static_assert(STAGES >= 2 + INFLIGHT, "need STAGES >= 2 + INFLIGHT");
  constexpr int LOOKAHEAD = STAGES - 1 - INFLIGHT;  // stages loaded ahead
  // Prologue: LOOKAHEAD commit groups (possibly empty).
#pragma unroll
  for (int s = 0; s < LOOKAHEAD; ++s) {
    if (s < KT)
      wgLoadStage<WG, STAGES>(base + s * Cfg::STAGE_BYTES, a, b, RB, row0, col0,
                              size_t(s) * WG_ROW_BYTES);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }

  for (int kt = 0; kt < KT; ++kt) {
    // Ready edge: groups for stages 0..kt+LOOKAHEAD-1 are committed, so
    // wait_group(LOOKAHEAD-1) means this thread's copies for stage kt have
    // landed; the proxy fence publishes them to the async proxy (wgmma operand
    // reads), and the barrier makes every thread's copies visible.
    // Reuse edge: before arriving here every warpgroup ran wgmma
    // wait_group(INFLIGHT) right after committing k-tile kt-1, so its wgmma
    // reads of k-tiles <= kt-1-INFLIGHT are retired. The prefetch below
    // writes slot (kt+LOOKAHEAD)%STAGES == (kt-1-INFLIGHT)%STAGES.
    asm volatile("cp.async.wait_group %0;" :: "n"(LOOKAHEAD - 1) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const int pf = kt + LOOKAHEAD;
    if (pf < KT)
      wgLoadStage<WG, STAGES>(base + (pf % STAGES) * Cfg::STAGE_BYTES, a, b, RB, row0,
                              col0, size_t(pf) * WG_ROW_BYTES);
    asm volatile("cp.async.commit_group;" ::: "memory");

    const uint32_t st = base + (kt % STAGES) * Cfg::STAGE_BYTES;
    const uint32_t aH = st + wg * 64 * WG_ROW_BYTES;
    const uint32_t aX = aH + Cfg::A_BYTES;
    const uint32_t bH = st + 2 * Cfg::A_BYTES;
    const uint32_t bX = bH + Cfg::B_BYTES;
    wgFence();
#pragma unroll
    for (int kk = 0; kk < WG_ROW_BYTES / 32; ++kk) {
      // 32 bytes along the 128B row: 16 fp16 (hi*hi) / 32 e4m3 (cross block).
      const uint32_t off = kk * 32;
      wgmmaF16(dh, wgDesc(aH + off), wgDesc(bH + off));
      wgmmaE4m3(dx, wgDesc(aX + off), wgDesc(bX + off));
    }
    wgCommit();
    wgWait<INFLIGHT>();
  }
  wgWait<0>();  // accumulators are final before the epilogue reads them
  asm volatile("cp.async.wait_group 0;" ::: "memory");  // only empty groups remain

  // Accumulator layout (m64nN f32): warp w of the warpgroup owns rows
  // 16w..16w+15; d[4j+2h+e] is at row (lane/4) + 8h, column 8j + 2(lane%4) + e.
  // A' = A*2^eA, B' = B*2^eB, so C = (dh + dx*2^-11) * 2^-(eA+eB).
  const int sh = -(scaleExp(*a.mx) + scaleExp(*b.mx));
  const int lane = tid & 31, w = (tid >> 5) & 3;
  float lmax = 0.f;
#pragma unroll
  for (int j = 0; j < WG_BN / 8; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const size_t r = row0 + wg * 64 + w * 16 + (lane >> 2) + h * 8;
      const size_t cc = col0 + j * 8 + (lane & 3) * 2;
      const int i0 = 4 * j + 2 * h;
      const float v0 = ldexpf(fmaf(dx[i0], LO_INV, dh[i0]), sh);
      const float v1 = ldexpf(fmaf(dx[i0 + 1], LO_INV, dh[i0 + 1]), sh);
      if (r >= valid || cc >= valid) continue;
      float* q = cOut + r * ld + cc;
      if (cc + 1 < valid && (reinterpret_cast<uintptr_t>(q) & 7) == 0) {
        *reinterpret_cast<float2*>(q) = make_float2(v0, v1);
        lmax = fmaxf(lmax, fmaxf(fabsf(v0), fabsf(v1)));
      } else {
        q[0] = v0;
        lmax = fmaxf(lmax, fabsf(v0));
        if (cc + 1 < valid) {
          q[1] = v1;
          lmax = fmaxf(lmax, fabsf(v1));
        }
      }
    }
  }
  if (maxOut != nullptr) {
    lmax = warpMax(lmax);
    if (lane == 0) atomicMax(maxOut, __float_as_uint(lmax));
  }
#endif  // __CUDA_ARCH_FEAT_SM90_ALL
}

// Issue one stage: A tile (BM x 32) and B tile (32 x 64), hi and lo planes.
template <int MI>
__device__ __forceinline__ void loadStage(bf16* st, Split a, Split b, size_t P,
                                          size_t row0, size_t col0, size_t k) {
  using Cfg = TileCfg<MI>;
  bf16* aH = st;
  bf16* aL = st + Cfg::A_ELEMS;
  bf16* bH = st + 2 * Cfg::A_ELEMS;
  bf16* bL = bH + Cfg::B_ELEMS;
  // A: BM rows x 4 chunks of 8 bf16.
#pragma unroll
  for (int it = 0; it < (Cfg::BM * 4) / TC_THREADS; ++it) {
    const int v = threadIdx.x + it * TC_THREADS;
    const int r = v >> 2, c = (v & 3) * 8;
    const size_t g = (row0 + r) * P + k + c;
    cpAsync16(aH + r * TC_AST + c, a.hi + g);
    cpAsync16(aL + r * TC_AST + c, a.lo + g);
  }
  // B: 32 rows x 8 chunks of 8 bf16.
#pragma unroll
  for (int it = 0; it < (TC_BK * 8) / TC_THREADS; ++it) {
    const int v = threadIdx.x + it * TC_THREADS;
    const int r = v >> 3, c = (v & 7) * 8;
    const size_t g = (k + r) * P + col0 + c;
    cpAsync16(bH + r * TC_BST + c, b.hi + g);
    cpAsync16(bL + r * TC_BST + c, b.lo + g);
  }
}

// MI = number of 16-row MMA fragments per warp; CTA tile = (32*MI) x 64.
// Four warps in a 2x2 grid; each warp owns (16*MI) x 32 outputs.
// SPLIT_OUT: write hi/lo planes (padded, no bounds); else FP32 size x size.
template <int MI, bool SPLIT_OUT>
__global__ void __launch_bounds__(TC_THREADS)
bf16x3Gemm(Split a, Split b, Split cSplit, float* cOut, size_t P, size_t size) {
  using Cfg = TileCfg<MI>;
  extern __shared__ __align__(16) unsigned char smemRaw[];
  bf16* smem = reinterpret_cast<bf16*>(smemRaw);

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int wr = (warp >> 1) * (16 * MI), wc = (warp & 1) * 32;
  const size_t row0 = size_t(blockIdx.y) * Cfg::BM;
  const size_t col0 = size_t(blockIdx.x) * TC_BN;
  const int KT = static_cast<int>(P / TC_BK);
  float acc[MI][4][4] = {};

  // Prologue: fill STAGES-1 slots; one commit group per stage (possibly empty).
#pragma unroll
  for (int s = 0; s < TC_STAGES - 1; ++s) {
    if (s < KT) loadStage<MI>(smem + s * Cfg::STAGE_ELEMS, a, b, P, row0, col0,
                              size_t(s) * TC_BK);
    cpAsyncCommit();
  }

  for (int kt = 0; kt < KT; ++kt) {
    // Ready: this thread's group for stage kt has landed; the barrier makes
    // every thread's copies visible. It also is the reuse edge: all warps have
    // finished reading slot (kt-1)%STAGES, which the prefetch below overwrites.
    cpAsyncWait<TC_STAGES - 2>();
    __syncthreads();
    const int pf = kt + TC_STAGES - 1;
    if (pf < KT) loadStage<MI>(smem + (pf % TC_STAGES) * Cfg::STAGE_ELEMS, a, b, P,
                               row0, col0, size_t(pf) * TC_BK);
    cpAsyncCommit();

    const bf16* st = smem + (kt % TC_STAGES) * Cfg::STAGE_ELEMS;
    const bf16* aH = st;
    const bf16* aL = st + Cfg::A_ELEMS;
    const bf16* bH = st + 2 * Cfg::A_ELEMS;
    const bf16* bL = bH + Cfg::B_ELEMS;
#pragma unroll
    for (int kk = 0; kk < TC_BK; kk += 16) {
      unsigned ah[MI][4], al[MI][4], bh[4][2], bl[4][2];
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const int off = (wr + i * 16 + (lane & 15)) * TC_AST + kk + (lane >> 4) * 8;
        ldsmX4(ah[i], aH + off);
        ldsmX4(al[i], aL + off);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int off = (kk + (lane & 15)) * TC_BST + wc + j * 8;
        ldsmX2T(bh[j], bH + off);
        ldsmX2T(bl[j], bL + off);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          mmaBf16(acc[i][j], al[i], bh[j]);
          mmaBf16(acc[i][j], ah[i], bl[j]);
          mmaBf16(acc[i][j], ah[i], bh[j]);
        }
      }
    }
  }
  cpAsyncWait<0>();  // drain (only empty groups remain)

  // Accumulator layout: d0,d1 at (g, 2t..2t+1), d2,d3 at (g+8, 2t..2t+1).
#pragma unroll
  for (int i = 0; i < MI; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const size_t r = row0 + wr + i * 16 + (lane >> 2) + h * 8;
        const size_t c = col0 + wc + j * 8 + (lane & 3) * 2;
        const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
        if (SPLIT_OUT) {
          // Padded rows/cols are exactly zero because padded operands are zero.
          __nv_bfloat162 hv, lv;
          splitPair(v0, v1, hv, lv);
          *reinterpret_cast<__nv_bfloat162*>(cSplit.hi + r * P + c) = hv;
          *reinterpret_cast<__nv_bfloat162*>(cSplit.lo + r * P + c) = lv;
        } else {
          if (r >= size || c >= size) continue;
          float* q = cOut + r * size + c;
          if (c + 1 < size && (reinterpret_cast<uintptr_t>(q) & 7) == 0) {
            *reinterpret_cast<float2*>(q) = make_float2(v0, v1);
          } else {
            q[0] = v0;
            if (c + 1 < size) q[1] = v1;
          }
        }
      }
    }
  }
}

template <int MI, bool SPLIT_OUT>
void launchGemm(Split a, Split b, Split c, float* out, size_t P, size_t size) {
  using Cfg = TileCfg<MI>;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(bf16x3Gemm<MI, SPLIT_OUT>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::SMEM_BYTES);
    configured = true;
  }
  const dim3 grid(unsigned(P / TC_BN), unsigned(P / Cfg::BM));
  bf16x3Gemm<MI, SPLIT_OUT><<<grid, TC_THREADS, Cfg::SMEM_BYTES>>>(a, b, c, out, P, size);
}

// Fallback: C = A*B on row-major split planes (mma.sync kernel).
void multiplySync(Split a, Split b, Split c, float* out, size_t P, size_t size) {
  const bool large = (P / TC_BN) * (P / 128) >= TC_LARGE_TILE_MIN_CTAS;
  if (out) {
    if (large) launchGemm<4, false>(a, b, c, out, P, size);
    else       launchGemm<2, false>(a, b, c, out, P, size);
  } else {
    if (large) launchGemm<4, true>(a, b, c, out, P, size);
    else       launchGemm<2, true>(a, b, c, out, P, size);
  }
}

template <int WG, int STAGES, int INFLIGHT>
void launchWgmma(Mat a, Mat b, float* out, size_t ld, size_t valid, unsigned int* maxOut,
                 size_t P) {
  using Cfg = WgCfg<WG, STAGES>;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(wgmmaGemm<WG, STAGES, INFLIGHT>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::SMEM_BYTES);
    configured = true;
  }
  const dim3 grid(unsigned(P / WG_BN), unsigned(P / Cfg::BM));
  wgmmaGemm<WG, STAGES, INFLIGHT><<<grid, Cfg::THREADS, Cfg::SMEM_BYTES>>>(
      a, b, out, ld, valid, maxOut, P);
}

// H2: one-warpgroup 64x64 tiles use 99328 B rather than the former large
// tile's 197632 B, permitting two CTAs per H20 SM by shared-memory capacity.
// Large grids retain one WGMMA group in flight with cp.async lookahead 1;
// smaller grids retain r45's drained-per-k-tile path and lookahead 2.
// Keep the dispatch threshold based on the former 128-row grid so the
// small-workload control path remains exactly the same as r45.
constexpr size_t WG_LARGE_MIN_CTAS = 4 * 78;

// sm_90a path: C = A*B with A row-major planes and B transposed planes.
void multiplyWg(Mat a, Mat b, float* out, size_t ld, size_t valid, unsigned int* maxOut,
                size_t P) {
  const bool large = (P / WG_BN) * (P / 128) >= WG_LARGE_MIN_CTAS;
  if (large) launchWgmma<1, 3, 1>(a, b, out, ld, valid, maxOut, P);
  else       launchWgmma<1, 3, 0>(a, b, out, ld, valid, maxOut, P);
}

// 1 if the loaded image carries the sm_90a wgmma kernel body. A property of
// the compiled binary (not of any input), so it is determined once.
int g_wgmmaMode = -1;
bool useWgmma() {
  if (g_wgmmaMode < 0) {
    int* flag = nullptr;
    int host = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&flag), sizeof(int)) == cudaSuccess) {
      probeWgmma<<<1, 1>>>(flag);
      if (cudaMemcpy(&host, flag, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
        host = 0;
      cudaFree(flag);
    }
    g_wgmmaMode = (host == 1) ? 1 : 0;
  }
  return g_wgmmaMode == 1;
}


__global__ void identity(float* output, size_t size) {
  const size_t count = size * size;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(blockDim.x) * gridDim.x)
    output[i] = (i / size == i % size) ? 1.f : 0.f;
}

// Reusable scratch (buffer only; contents are rewritten on every call).
bf16* g_scratch = nullptr;
size_t g_scratchBytes = 0;

bf16* scratchFor(size_t bytes) {
  if (bytes > g_scratchBytes) {
    if (g_scratch) cudaFree(g_scratch);
    g_scratch = nullptr;
    g_scratchBytes = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&g_scratch), bytes) != cudaSuccess) {
      g_scratch = nullptr;
      return nullptr;
    }
    g_scratchBytes = bytes;
  }
  return g_scratch;
}

// sm_90a path. Every matrix is held as fp16 hi + e4m3 cross planes scaled by
// a power of two derived from its max |entry| (computed on device: maxAbs for
// the input, the producing GEMM's epilogue for intermediates). Non-final
// GEMMs write FP32 into tmp, then splitScaled builds the next operand.
void powerWg(const float* in, size_t n, float* out, size_t size, size_t steps,
             size_t high) {
  const size_t P = (size + PAD - 1) / PAD * PAD;
  const size_t plane = 2 * P * P;                   // bytes per plane
  const int mats = steps > 1 ? 3 : 1;               // input + two ping-pong
  const size_t slots = steps + 1;                   // max|X| per produced matrix
  const size_t head = (slots * sizeof(unsigned int) + 1023) / 1024 * 1024;
  const size_t tmpBytes = steps > 1 ? P * P * sizeof(float) : 0;
  unsigned char* base = reinterpret_cast<unsigned char*>(
      scratchFor(head + size_t(mats) * 4 * plane + tmpBytes));
  if (!base) return;
  unsigned int* mx = reinterpret_cast<unsigned int*>(base);
  float* tmp = reinterpret_cast<float*>(base + head + size_t(mats) * 4 * plane);
  auto matAt = [&](int m, unsigned int* slot) {
    unsigned char* p = base + head + size_t(m) * 4 * plane;
    return Mat{p, p + plane, p + 2 * plane, p + 3 * plane, slot};
  };
  cudaMemsetAsync(mx, 0, slots * sizeof(unsigned int));

  const dim3 sgrid(unsigned(P / SPLIT_TILE), unsigned(P / SPLIT_TILE));
  const dim3 sblock(SPLIT_TILE, SPLIT_ROWS);
  const Mat x = matAt(0, mx);
  {
    const size_t count = size * size;
    size_t blocks = (count / 4 + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 78 * 8) blocks = 78 * 8;
    maxAbsKernel<<<unsigned(blocks), 256>>>(in, count, mx);
    splitScaled<<<sgrid, sblock>>>(in, size, size, P, x);
  }

  int next = 1;          // ping-pong matrices 1 and 2; 0 is the input
  size_t slot = 1;
  Mat current = x;
  auto step = [&](const Mat rhs) {
    if (steps == 1) {
      multiplyWg(current, rhs, out, size, size, nullptr, P);
    } else {
      const Mat dst = matAt(next, mx + slot);
      ++slot;
      multiplyWg(current, rhs, tmp, P, P, dst.mx, P);
      splitScaled<<<sgrid, sblock>>>(tmp, P, P, P, dst);
      current = dst;
      next = 3 - next;
    }
    --steps;
  };
  for (size_t bit = high >> 1; bit != 0; bit >>= 1) {
    step(current);
    if (n & bit) step(x);
  }
}

// Fallback (image without sm_90a): BF16x3 mma.sync on row-major split planes.
void powerSync(const float* in, size_t n, float* out, size_t size, size_t steps,
               size_t high) {
  const size_t P = (size + PAD - 1) / PAD * PAD;
  const size_t plane = P * P;                       // bf16 elements per plane
  const int mats = steps > 1 ? 3 : 1;
  bf16* base = scratchFor(size_t(mats) * 4 * plane * sizeof(bf16));
  if (!base) return;
  auto quadAt = [&](int m) {
    bf16* p = base + size_t(m) * 4 * plane;
    return Quad{p, p + plane, p + 2 * plane, p + 3 * plane};
  };
  const Quad x = quadAt(0);
  Quad ping[2] = {x, x};
  if (mats == 3) {
    ping[0] = quadAt(1);
    ping[1] = quadAt(2);
  }
  {
    const dim3 grid(unsigned(P / SPLIT_TILE), unsigned(P / SPLIT_TILE));
    splitInput<<<grid, dim3(SPLIT_TILE, SPLIT_ROWS)>>>(in, x, size, P);
  }
  unsigned int next = 0;
  Quad current = x;
  auto step = [&](const Quad rhs) {
    if (steps == 1) {
      multiplySync(Split{current.hi, current.lo}, Split{rhs.hi, rhs.lo},
                   Split{current.hi, current.lo}, out, P, size);
    } else {
      multiplySync(Split{current.hi, current.lo}, Split{rhs.hi, rhs.lo},
                   Split{ping[next].hi, ping[next].lo}, nullptr, P, size);
      current = ping[next];
      next ^= 1;
    }
    --steps;
  };
  for (size_t bit = high >> 1; bit != 0; bit >>= 1) {
    step(current);
    if (n & bit) step(x);
  }
}
} // namespace

// Both matrices are contiguous row-major FP32 device allocations.
extern "C" void solution(const float* input_matrix, const size_t n,
                         float* output_matrix, size_t size) {
  if (size == 0) return;
  const size_t bytes = size * size * sizeof(float);
  if (n == 0) {
    const size_t blocks = (size * size + 255) / 256;
    identity<<<static_cast<unsigned int>(blocks < 65535 ? blocks : 65535), 256>>>(
        output_matrix, size);
    return;
  }
  if (n == 1) {
    if (input_matrix != output_matrix)
      cudaMemcpyAsync(output_matrix, input_matrix, bytes, cudaMemcpyDeviceToDevice);
    return;
  }

  // Number of GEMMs for left-to-right binary powering starting at A.
  size_t high = 1;
  size_t steps = 0;
  for (size_t p = n; p > 1; p >>= 1) {
    high <<= 1;
    ++steps;
    if (p & 1) ++steps;
  }

  // In both paths the input is fully consumed into split planes before any
  // write to output_matrix, so input_matrix == output_matrix is safe.
  if (useWgmma()) {
    powerWg(input_matrix, n, output_matrix, size, steps, high);
  } else {
    powerSync(input_matrix, n, output_matrix, size, steps, high);
  }
}
