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
#include <cstddef>
#include <cstdint>

// Pre-split operands + cp.async multistage pipeline.
// Every GEMM operand lives in global memory as zero-padded bf16 planes
// (hi = bf16_rn(x), lo = bf16_rn(x - hi)) of side P = roundup(size, 128),
// stored both row-major (X) and transposed (X^T). The input is split once per
// call; every non-final GEMM writes its result directly in split form (both
// orientations) from the epilogue, the final GEMM writes FP32.
//
// Main path (sm_90a image): wgmma.mma_async m64n64k16 with both operands
// K-major in 128B-swizzled shared memory (A from X, B from rhs^T), three
// wgmma per k16 (Alo*Bhi + Ahi*Blo + Ahi*Bhi, FP32 accumulate). Tiles are
// staged with 16-byte cp.async by all threads into a STAGES-slot ring.
// Fallback (image without sm_90a features, detected once at run time): the
// previous ldmatrix + mma.sync kernel on the row-major planes.
// Schedule below describes the large-grid sm_90a variant. The small-grid
// variant has the same tile/storage but cp.async pending_groups=1 and
// INFLIGHT=0; the mma.sync fallback retains its separate TileCfg layout.
// @schedule
// {
//   "version": 1,
//   "algorithm": {
//     "family": "Matrix power by left-to-right binary powering with pre-split BF16x3 tensor-core GEMM",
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

// D(64x64, FP32) += A(64x16, K-major smem) * B(16x64, stored N x K K-major smem).
__device__ __forceinline__ void wgmma64(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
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

// One stage: A rows [row0, row0+BM) and B^T rows [col0, col0+64), K slice
// [k, k+64), hi and lo planes, into the swizzled layout.
template <int WG, int STAGES>
__device__ __forceinline__ void wgLoadStage(uint32_t st, const Quad& a, const Quad& b,
                                            size_t P, size_t row0, size_t col0, size_t k) {
  using Cfg = WgCfg<WG, STAGES>;
  const int tid = threadIdx.x;
#pragma unroll
  for (int it = 0; it < (Cfg::BM * 8) / Cfg::THREADS; ++it) {
    const int v = tid + it * Cfg::THREADS;
    const int r = v >> 3, c = v & 7;
    const uint32_t s = uint32_t(r * WG_ROW_BYTES + ((c ^ (r & 7)) << 4));
    const size_t g = (row0 + r) * P + k + size_t(c) * 8;
    cpAsync16s(st + s, a.hi + g);
    cpAsync16s(st + Cfg::A_BYTES + s, a.lo + g);
  }
#pragma unroll
  for (int it = 0; it < (WG_BN * 8) / Cfg::THREADS; ++it) {
    const int v = tid + it * Cfg::THREADS;
    const int r = v >> 3, c = v & 7;
    const uint32_t s = uint32_t(r * WG_ROW_BYTES + ((c ^ (r & 7)) << 4));
    const size_t g = (col0 + r) * P + k + size_t(c) * 8;
    cpAsync16s(st + 2 * Cfg::A_BYTES + s, b.hiT + g);
    cpAsync16s(st + 2 * Cfg::A_BYTES + Cfg::B_BYTES + s, b.loT + g);
  }
}
#endif  // __CUDA_ARCH_FEAT_SM90_ALL

// C = A * B. a: row-major planes used; b: transposed planes used.
// SPLIT_OUT: write c in all four planes (padded, no bounds); else FP32 out.
// INFLIGHT = wgmma commit groups left pending at the end of a k-tile (0 or 1).
// With INFLIGHT = 1 the tensor pipe keeps executing k-tile kt while the
// warpgroups pass the barrier, issue the next prefetch and the k-tile kt+1
// wgmmas; the cp.async lookahead shrinks to STAGES-2 so the slot a prefetch
// overwrites, (kt-2)%STAGES, is already retired by every warpgroup.
template <int WG, int STAGES, int INFLIGHT, bool SPLIT_OUT>
__global__ void __launch_bounds__(128 * WG, 1)
wgmmaGemm(Quad a, Quad b, Quad c, float* cOut, size_t P, size_t size) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using Cfg = WgCfg<WG, STAGES>;
  extern __shared__ unsigned char wgSmem[];
  const uint32_t raw = static_cast<uint32_t>(__cvta_generic_to_shared(wgSmem));
  const uint32_t base = (raw + 1023u) & ~1023u;

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const size_t row0 = size_t(blockIdx.y) * Cfg::BM;
  const size_t col0 = size_t(blockIdx.x) * WG_BN;
  const int KT = static_cast<int>(P / WG_BK);
  float d[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) d[i] = 0.f;

  static_assert(INFLIGHT == 0 || INFLIGHT == 1, "INFLIGHT must be 0 or 1");
  static_assert(STAGES >= 2 + INFLIGHT, "need STAGES >= 2 + INFLIGHT");
  constexpr int LOOKAHEAD = STAGES - 1 - INFLIGHT;  // stages loaded ahead
  // Prologue: LOOKAHEAD commit groups (possibly empty).
#pragma unroll
  for (int s = 0; s < LOOKAHEAD; ++s) {
    if (s < KT)
      wgLoadStage<WG, STAGES>(base + s * Cfg::STAGE_BYTES, a, b, P, row0, col0,
                              size_t(s) * WG_BK);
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
      wgLoadStage<WG, STAGES>(base + (pf % STAGES) * Cfg::STAGE_BYTES, a, b, P, row0,
                              col0, size_t(pf) * WG_BK);
    asm volatile("cp.async.commit_group;" ::: "memory");

    const uint32_t st = base + (kt % STAGES) * Cfg::STAGE_BYTES;
    const uint32_t aH = st + wg * 64 * WG_ROW_BYTES;
    const uint32_t aL = aH + Cfg::A_BYTES;
    const uint32_t bH = st + 2 * Cfg::A_BYTES;
    const uint32_t bL = bH + Cfg::B_BYTES;
    wgFence();
#pragma unroll
    for (int kk = 0; kk < WG_BK / 16; ++kk) {
      const uint32_t off = kk * 32;  // 16 bf16 along K inside the 128B row
      wgmma64(d, wgDesc(aL + off), wgDesc(bH + off));
      wgmma64(d, wgDesc(aH + off), wgDesc(bL + off));
      wgmma64(d, wgDesc(aH + off), wgDesc(bH + off));
    }
    wgCommit();
    wgWait<INFLIGHT>();
  }
  wgWait<0>();  // accumulators are final before the epilogue reads them
  asm volatile("cp.async.wait_group 0;" ::: "memory");  // only empty groups remain

  // Accumulator layout (m64nN f32): warp w of the warpgroup owns rows
  // 16w..16w+15; d[4j+2h+e] is at row (lane/4) + 8h, column 8j + 2(lane%4) + e.
  const int lane = tid & 31, w = (tid >> 5) & 3;
#pragma unroll
  for (int j = 0; j < WG_BN / 8; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const size_t r = row0 + wg * 64 + w * 16 + (lane >> 2) + h * 8;
      const size_t cc = col0 + j * 8 + (lane & 3) * 2;
      const float v0 = d[4 * j + 2 * h], v1 = d[4 * j + 2 * h + 1];
      if (SPLIT_OUT) {
        // Padded rows/cols are exactly zero because padded operands are zero.
        __nv_bfloat162 hv, lv;
        splitPair(v0, v1, hv, lv);
        *reinterpret_cast<__nv_bfloat162*>(c.hi + r * P + cc) = hv;
        *reinterpret_cast<__nv_bfloat162*>(c.lo + r * P + cc) = lv;
        c.hiT[cc * P + r] = hv.x;
        c.hiT[(cc + 1) * P + r] = hv.y;
        c.loT[cc * P + r] = lv.x;
        c.loT[(cc + 1) * P + r] = lv.y;
      } else {
        if (r >= size || cc >= size) continue;
        float* q = cOut + r * size + cc;
        if (cc + 1 < size && (reinterpret_cast<uintptr_t>(q) & 7) == 0) {
          *reinterpret_cast<float2*>(q) = make_float2(v0, v1);
        } else {
          q[0] = v0;
          if (cc + 1 < size) q[1] = v1;
        }
      }
    }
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

template <int WG, int STAGES, int INFLIGHT, bool SPLIT_OUT>
void launchWgmma(Quad a, Quad b, Quad c, float* out, size_t P, size_t size) {
  using Cfg = WgCfg<WG, STAGES>;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(wgmmaGemm<WG, STAGES, INFLIGHT, SPLIT_OUT>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::SMEM_BYTES);
    configured = true;
  }
  const dim3 grid(unsigned(P / WG_BN), unsigned(P / Cfg::BM));
  wgmmaGemm<WG, STAGES, INFLIGHT, SPLIT_OUT><<<grid, Cfg::THREADS, Cfg::SMEM_BYTES>>>(
      a, b, c, out, P, size);
}

// H2: one-warpgroup 64x64 tiles use 99328 B rather than the former large
// tile's 197632 B, permitting two CTAs per H20 SM by shared-memory capacity.
// Large grids retain one WGMMA group in flight with cp.async lookahead 1;
// smaller grids retain r45's drained-per-k-tile path and lookahead 2.
// Keep the dispatch threshold based on the former 128-row grid so the
// small-workload control path remains exactly the same as r45.
constexpr size_t WG_LARGE_MIN_CTAS = 4 * 78;

// sm_90a path: C = A*B with A row-major planes and B transposed planes.
void multiplyWg(Quad a, Quad b, Quad c, float* out, size_t P, size_t size) {
  const bool large = (P / WG_BN) * (P / 128) >= WG_LARGE_MIN_CTAS;
  if (out) {
    if (large) launchWgmma<1, 3, 1, false>(a, b, c, out, P, size);
    else       launchWgmma<1, 3, 0, false>(a, b, c, out, P, size);
  } else {
    if (large) launchWgmma<1, 3, 1, true>(a, b, c, out, P, size);
    else       launchWgmma<1, 3, 0, true>(a, b, c, out, P, size);
  }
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

void multiply(bool wgPath, Quad a, Quad b, Quad c, float* out, size_t P, size_t size) {
  if (wgPath) {
    multiplyWg(a, b, c, out, P, size);
  } else {
    multiplySync(Split{a.hi, a.lo}, Split{b.hi, b.lo}, Split{c.hi, c.lo}, out, P, size);
  }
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

  const bool wgPath = useWgmma();
  const size_t P = (size + PAD - 1) / PAD * PAD;
  const size_t plane = P * P;                       // bf16 elements per plane
  const int mats = steps > 1 ? 3 : 1;               // input + two ping-pong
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

  // The input is fully consumed into x before any write to output_matrix,
  // so input_matrix == output_matrix is safe.
  {
    const dim3 grid(unsigned(P / SPLIT_TILE), unsigned(P / SPLIT_TILE));
    splitInput<<<grid, dim3(SPLIT_TILE, SPLIT_ROWS)>>>(input_matrix, x, size, P);
  }

  unsigned int next = 0;
  Quad current = x;
  auto step = [&](Quad rhs) {
    const bool last = (steps == 1);
    if (last) {
      multiply(wgPath, current, rhs, current, output_matrix, P, size);
    } else {
      multiply(wgPath, current, rhs, ping[next], nullptr, P, size);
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
