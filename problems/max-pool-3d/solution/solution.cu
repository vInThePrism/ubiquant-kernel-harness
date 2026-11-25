/*
Adapted from pytorch/pytorch, commit 8d5a3010668c665b4f8cc44e07c5a777a0d9abc2
aten/src/ATen/native/cuda/DilatedMaxPool3d.cu
BSD-3-Clause; original project license follows.

From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

From Caffe2:

Copyright (c) 2016-present, Facebook Inc. All rights reserved.

All contributions by Facebook:
Copyright (c) 2016 Facebook Inc.

All contributions by Google:
Copyright (c) 2015 Google Inc.
All rights reserved.

All contributions by Yangqing Jia:
Copyright (c) 2015 Yangqing Jia
All rights reserved.

All contributions by Kakao Brain:
Copyright 2019-2020 Kakao Brain

All contributions by Cruise LLC:
Copyright (c) 2022 Cruise LLC.
All rights reserved.

All contributions by Tri Dao:
Copyright (c) 2024 Tri Dao.
All rights reserved.

All contributions by Arm:
Copyright (c) 2021, 2023-2025 Arm Limited and/or its affiliates

All contributions from Caffe:
Copyright(c) 2013, 2014, 2015, the respective contributors
All rights reserved.

All other contributions:
Copyright(c) 2015, 2016 the respective contributors
All rights reserved.

Caffe2 uses a copyright model similar to Caffe: each contributor holds
copyright over their contributions to Caffe2. The project versioning records
all such contribution and copyright details. If a contributor wants to further
mark their specific copyright on a particular contribution, they should
indicate their copyright solely in the commit message of the change when it is
committed.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

*/
#include <cuda_runtime.h>

namespace {
// Only <cuda_runtime.h> is platform-verified; avoid <cstdint>/<math_constants.h>.
using index_t = long long;

__device__ __forceinline__ index_t clip_end(index_t end, index_t size) {
    return end < size ? end : size;
}

// PyTorch's single-output forward kernel, specialized to contiguous HWD.
// Threads advance along D; an entire warp writes consecutive outputs.
__global__ void max_pool3d_single_out_frame(
    const float* input, float* output,
    index_t H, index_t W, index_t D,
    index_t Ho, index_t Wo, index_t Do,
    int kernel_size, int stride, int padding, int dilation) {
    const index_t oColumn = index_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (oColumn >= Do) return;
    // Flatten H/W rows so the launch does not depend on the grid.z limit.
    for (index_t row = index_t(blockIdx.y) * blockDim.y + threadIdx.y;
         row < Ho * Wo; row += index_t(gridDim.y) * blockDim.y) {
        const index_t oFrame = row / Wo;
        const index_t oRow = row % Wo;
        index_t tStart = oFrame * stride - padding;
        index_t hStart = oRow * stride - padding;
        index_t wStart = oColumn * stride - padding;
        const index_t tEnd = clip_end(tStart + index_t(kernel_size - 1) * dilation + 1, H);
        const index_t hEnd = clip_end(hStart + index_t(kernel_size - 1) * dilation + 1, W);
        // torch.nn.functional.max_pool3d (tensara def.py): dilation applies to all three axes.
        const index_t wEnd = clip_end(wStart + index_t(kernel_size - 1) * dilation + 1, D);
        // Clip the start without changing its dilation residue class.
        if (tStart < 0) tStart += ((-tStart + dilation - 1) / dilation) * dilation;
        if (hStart < 0) hStart += ((-hStart + dilation - 1) / dilation) * dilation;
        if (wStart < 0) wStart += ((-wStart + dilation - 1) / dilation) * dilation;
        float maximum = __int_as_float(0xff800000); // -inf
        for (index_t t = tStart; t < tEnd; t += dilation) {
            for (index_t h = hStart; h < hEnd; h += dilation) {
                const index_t base = (t * W + h) * D;
                for (index_t w = wStart; w < wEnd; w += dilation) {
                    const float value = input[base + w];
                    if ((maximum < value) || (value != value)) maximum = value;
                }
            }
        }
        output[row * Do + oColumn] = maximum;
    }
}

// ---------------------------------------------------------------------------
// H-streaming separable pooling (single pass, each input plane read once per CTA).
//
// Compact grid: with g = gcd(stride, dilation), every sampled coordinate
// x = o*stride - padding + k*dilation satisfies x = r (mod g), r = (-padding) mod g.
// Writing x = r + g*c turns each axis into a pooling over c with stride S = stride/g,
// dilation DL = dilation/g, padding Pc = (padding + r)/g and length Lc = #{x<L, x=r mod g}.
// The window of output o in compact coordinates is [o*S - Pc + k*DL], identical to the
// original window, so values (and -inf padding) are unchanged.
//
// A CTA owns TW x TD outputs in (W,D) and HC outputs along H. It walks the input
// H planes its outputs need; per plane: raw tile -> smem, D-max -> dred, W-max ->
// per-thread ring slot, and when a plane completes an output's H window, the H-max
// over the ring is written. The next plane is prefetched into registers while the
// current one is reduced. Max is separable because the window is a Cartesian product.
// ---------------------------------------------------------------------------
// NaN-propagating max in one instruction (PTX max.NaN.f32, sm_80+; also valid in the
// compute_90 PTX nvcc emits alongside sm_90a, so no __CUDA_ARCH_FEAT_SM90_ALL guard).
// Replaces the compare/compare/select triple: any NaN operand yields NaN, matching
// torch's `val > max || isnan(val)` update; +-0 ties compare equal under allclose.
__device__ __forceinline__ float nan_max(float m, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float r;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(m), "f"(v));
    return r;
#else
    return ((m < v) || (v != v)) ? v : m;
#endif
}

// Raw-tile element moved per load: a scalar (any gcd) or an aligned float4 (g == 1,
// D % 4 == 0, 16B-aligned input). The float4 form cuts the load + st.shared
// instruction count of the plane fill ~4x; r50->r52 showed this kernel is issue-bound.
template <bool VEC> struct RawElem { using T = float; };
template <> struct RawElem<true> { using T = float4; };

// Load one compact H plane of the raw tile into registers (-inf outside the input).
template <bool VEC, int NLD>
__device__ __forceinline__ void load_plane(typename RawElem<VEC>::T (&buf)[NLD],
                                           const int (&off)[NLD],
                                           const float* __restrict__ in, int hc, int Hc,
                                           int r, int G, index_t W, index_t D) {
    const float ninf = __int_as_float(0xff800000);
    const bool hv = hc >= 0 && hc < Hc;
    const float* base = in + (hv ? index_t(r + G * hc) * W * D : index_t(0));
#pragma unroll
    for (int i = 0; i < NLD; ++i) {
        if constexpr (VEC) {
            buf[i] = (hv && off[i] >= 0)
                         ? __ldg(reinterpret_cast<const float4*>(base + off[i]))
                         : make_float4(ninf, ninf, ninf, ninf);
        } else {
            buf[i] = (hv && off[i] >= 0) ? __ldg(base + off[i]) : ninf;
        }
    }
}

// Generic D-max of one dred entry: K samples at stride DL starting at src.
template <int K, int DL>
__device__ __forceinline__ float dmax_generic(const float* src) {
    float m = __int_as_float(0xff800000);
#pragma unroll
    for (int k = 0; k < K; ++k) m = nan_max(m, src[k * DL]);
    return m;
}

// Vectorized D-max of Q consecutive dred entries (DL == 1) from one smem run.
// src is 16B-aligned and holds compact D columns starting DSH before the first
// window, so entry i's window is src[DSH + i*S .. DSH + i*S + K - 1]. The run is
// read with LDS.128 (vs K scalar LDS per entry) and reduced in registers via S-block
// maxima: with K = A*S + B, entry i = max(blk[i..i+A-1], first B of block i+A).
template <int K, int S, int Q, int DSH>
__device__ __forceinline__ void dmax_vec_run(const float* src, float (&res)[Q]) {
    constexpr int NEED = DSH + (Q - 1) * S + K;  // columns read from src
    constexpr int NF = (NEED + 3) / 4;
    constexpr int A = K / S, B = K - A * S;
    float v[NF * 4];
#pragma unroll
    for (int f = 0; f < NF; ++f) {
        const float4 x = reinterpret_cast<const float4*>(src)[f];
        v[4 * f] = x.x; v[4 * f + 1] = x.y; v[4 * f + 2] = x.z; v[4 * f + 3] = x.w;
    }
    // full[j]: max of all S columns of block j (blocks 0 .. Q+A-2 are needed whole).
    // pre[j]:  max of the first B columns of block j (blocks A .. Q+A-1).
    // Entry i's window covers blocks i..i+A-1 entirely plus the first B of block i+A.
    // (r67 bug: it used the FULL block i+A for every i except the last, widening the
    // D window from K to (A+1)*S and returning values from outside the window.)
    static_assert(B < S, "B must be a strict prefix of a block");
    float full[Q + A - 1];
#pragma unroll
    for (int j = 0; j < Q + A - 1; ++j) {
        float m = __int_as_float(0xff800000);
#pragma unroll
        for (int e = 0; e < S; ++e) m = nan_max(m, v[DSH + j * S + e]);
        full[j] = m;
    }
#pragma unroll
    for (int i = 0; i < Q; ++i) {
        float m = full[i];
#pragma unroll
        for (int a = 1; a < A; ++a) m = nan_max(m, full[i + a]);
#pragma unroll
        for (int e = 0; e < B; ++e) m = nan_max(m, v[DSH + (i + A) * S + e]);
        res[i] = m;
    }
}

template <int K, int S, int DL, int TW, int TD, int HC, int NT, bool VEC>
__global__ void __launch_bounds__(NT) pool_stream(
    const float* __restrict__ in, float* __restrict__ out,
    int Hc, int Wc, int Dc, int Pc, int r, int G,
    index_t W, index_t D, int Ho, int Wo, int Do) {
    using Elem = typename RawElem<VEC>::T;
    constexpr int VW = VEC ? 4 : 1;
    constexpr int SPAN = (K - 1) * DL + 1;
    constexpr int W_IN = (TW - 1) * S + SPAN;
    constexpr int D_IN = (TD - 1) * S + SPAN;
    // VEC: the tile starts at d0c rounded down to a multiple of 4 (shift dsh in [0,3]),
    // so each smem row holds D_IN + 3 values rounded up to whole float4s.
    constexpr int D_RS = VEC ? ((D_IN + 3 + 3) / 4) * 4 : D_IN;
    constexpr int NRAW = W_IN * D_RS;
    constexpr int NV = NRAW / VW;          // load slots per plane
    constexpr int VPR = D_RS / VW;         // load slots per smem row
    constexpr int NLD = (NV + NT - 1) / NT;
    constexpr int NDR = W_IN * TD;
    // d0c = blockIdx.x*TD*S - Pc, so its residue mod 4 is the same for every CTA.
    static_assert(!VEC || (TD * S) % 4 == 0, "VEC needs a CTA-invariant D alignment shift");
    constexpr int NOUT = TW * TD;
    constexpr int OPT = (NOUT + NT - 1) / NT;
    constexpr int NPL = (HC - 1) * S + SPAN;
    __shared__ __align__(16) float raw[NRAW];
    __shared__ __align__(16) float dred[NDR];
    __shared__ float ring[SPAN * NOUT];  // ring[slot * NOUT + o], private to the owner of o

    const float ninf = __int_as_float(0xff800000);
    const int tid = threadIdx.x;
    const int do0 = blockIdx.x * TD, wo0 = blockIdx.y * TW, ho0 = blockIdx.z * HC;
    const int d0c = do0 * S - Pc, w0c = wo0 * S - Pc, h0c = ho0 * S - Pc;
    // smem column 0 holds compact D coordinate d0c - dsh (a multiple of 4 when VEC).
    const int dsh = VEC ? (d0c & 3) : 0;
    const int dal = d0c - dsh;

    // Plane-relative global offsets of this thread's load slots (-1 = padding).
    // VEC (g == 1, r == 0, Dc == D, D % 4 == 0): a float4 at dcc % 4 == 0 is either
    // entirely inside [0, Dc) or entirely outside, so one test covers all 4 lanes.
    int off[NLD];
#pragma unroll
    for (int i = 0; i < NLD; ++i) {
        const int idx = tid + i * NT;
        int o = -1;
        if (idx < NV) {
            const int wr = idx / VPR, dc = (idx - wr * VPR) * VW;
            const int wc = w0c + wr, dcc = dal + dc;
            if (wc >= 0 && wc < Wc && dcc >= 0 && dcc < Dc)
                o = static_cast<int>(index_t(r + G * wc) * D + (r + G * dcc));
        }
        off[i] = o;
    }

    Elem buf[NLD];
    load_plane<VEC, NLD>(buf, off, in, h0c, Hc, r, G, W, D);
    for (int p = 0; p < NPL; ++p) {
        // raw was last read by the D-max of plane p-1, which precedes its second barrier.
#pragma unroll
        for (int i = 0; i < NLD; ++i) {
            const int idx = tid + i * NT;
            if (idx < NV) reinterpret_cast<Elem*>(raw)[idx] = buf[i];
        }
        if (p + 1 < NPL) {  // in flight while this plane is reduced
            load_plane<VEC, NLD>(buf, off, in, h0c + p + 1, Hc, r, G, W, D);
        }
        __syncthreads();

        // D-max: raw[W_IN][D_RS] (window data starts at column dsh) -> dred[W_IN][TD].
        // dred was last read by the W-max of plane p-1, which precedes the barrier above.
        if constexpr (VEC && K == 7 && S == 3 && DL == 1) {
            // One thread per Q=4 consecutive dred entries of a row: its run starts at
            // column 12t (16B-aligned), 8 lanes per row hit banks 12t mod 32 -> each
            // LDS.128 quarter-warp phase is conflict-free. dsh is CTA-uniform.
            constexpr int Q = 4, TPR = TD / Q, NIT = W_IN * TPR;
            static_assert(TD % Q == 0 && (Q * S) % 4 == 0 && D_RS % 4 == 0, "vec D-max layout");
            static_assert((TPR - 1) * Q * S + ((3 + (Q - 1) * S + K + 3) / 4) * 4 <= D_RS,
                          "vec D-max run must stay inside the smem row");
#pragma unroll
            for (int it = tid; it < NIT; it += NT) {
                const int wr = it / TPR, t = it - wr * TPR;
                const float* src = raw + wr * D_RS + t * (Q * S);
                float res[Q];
                switch (dsh) {
                    case 0: dmax_vec_run<K, S, Q, 0>(src, res); break;
                    case 1: dmax_vec_run<K, S, Q, 1>(src, res); break;
                    case 2: dmax_vec_run<K, S, Q, 2>(src, res); break;
                    default: dmax_vec_run<K, S, Q, 3>(src, res); break;
                }
                *reinterpret_cast<float4*>(dred + wr * TD + t * Q) =
                    make_float4(res[0], res[1], res[2], res[3]);
            }
        } else if constexpr (K == 4 && S == 4 && DL == 1 && (D_RS % 4) == 0) {
            // Window of dd starts at row + dsh + 4*dd: float4 if dsh == 0, two float2 if
            // dsh is even (row stride and raw are 16B-aligned), else scalar.
            if (dsh == 0) {
#pragma unroll
                for (int j = tid; j < NDR; j += NT) {
                    const int wr = j / TD, dd = j - wr * TD;
                    const float4 v = *reinterpret_cast<const float4*>(raw + wr * D_RS + dd * 4);
                    dred[j] = nan_max(nan_max(v.x, v.y), nan_max(v.z, v.w));
                }
            } else if ((dsh & 1) == 0) {
#pragma unroll
                for (int j = tid; j < NDR; j += NT) {
                    const int wr = j / TD, dd = j - wr * TD;
                    const float* src = raw + wr * D_RS + dsh + dd * 4;
                    const float2 a = *reinterpret_cast<const float2*>(src);
                    const float2 b = *reinterpret_cast<const float2*>(src + 2);
                    dred[j] = nan_max(nan_max(a.x, a.y), nan_max(b.x, b.y));
                }
            } else {
#pragma unroll
                for (int j = tid; j < NDR; j += NT) {
                    const int wr = j / TD, dd = j - wr * TD;
                    dred[j] = dmax_generic<K, DL>(raw + wr * D_RS + dsh + dd * S);
                }
            }
        } else {
#pragma unroll
            for (int j = tid; j < NDR; j += NT) {
                const int wr = j / TD, dd = j - wr * TD;
                dred[j] = dmax_generic<K, DL>(raw + wr * D_RS + dsh + dd * S);
            }
        }
        __syncthreads();

        // W-max into the ring; complete an H window when plane p is its last plane.
        const int slot = p % SPAN;
        const int q = p - (SPAN - 1);
        const int jh = q / S;
        const bool done = q >= 0 && (q - jh * S) == 0 && jh < HC && (ho0 + jh) < Ho;
#pragma unroll
        for (int t = 0; t < OPT; ++t) {
            const int o = tid + t * NT;
            if (o < NOUT) {
                const int ow = o / TD, od = o - ow * TD;
                const float* src = dred + (ow * S) * TD + od;
                float m = ninf;
#pragma unroll
                for (int k = 0; k < K; ++k) m = nan_max(m, src[k * DL * TD]);
                ring[slot * NOUT + o] = m;
                if (done) {
                    float h = ninf;
#pragma unroll
                    for (int k = 0; k < K; ++k)
                        h = nan_max(h, ring[((jh * S + k * DL) % SPAN) * NOUT + o]);
                    const int wo = wo0 + ow, dout = do0 + od;
                    if (wo < Wo && dout < Do)
                        out[(index_t(ho0 + jh) * Wo + wo) * Do + dout] = h;
                }
            }
        }
    }
}

__device__ __forceinline__ float4 nan_max4(float4 a, float4 b) {
    return make_float4(nan_max(a.x, b.x), nan_max(a.y, b.y), nan_max(a.z, b.z), nan_max(a.w, b.w));
}

// ---------------------------------------------------------------------------
// Block-reduced streaming for compact S > 1, DL == 1, g == 1, float4 D rows.
// K = A*S + B. W rows of the tile are grouped into S-row blocks; each fill thread
// loads one block column (S float4 rows) and reduces it in registers to
//   bfull[j] = max over the S rows of block j      (j < TW+A-1)
//   bpre[j]  = max over the first B rows of block j (A <= j, B > 0)
// so W-max is A-1 (+1) float4 maxima per (ow, float4 column) and the D-max reads an
// 8-row W-reduced tile instead of the W_IN-row raw tile. Output window rows
// [ow*S, ow*S+K) = blocks ow..ow+A-1 entirely + first B rows of block ow+A.
// One fill item per thread (NT = items rounded to a warp). Prefetch an entire S-plane
// H block (S*S float4s), then keep A full H-block maxima in private registers.
// Combine these with the next block's B-plane prefix before the W/D reductions.
// Per output H: H/W-block register max -> fill -> sync -> W-max -> sync -> D-max.
// Next H block's loads are in flight throughout these shared-memory reductions.
// bfull/bpre are last read before sync 2; wred is last read before the next sync 1.
// ---------------------------------------------------------------------------
template <int K, int S, int TW, int TD> struct BlkCfg {
    static constexpr int A = K / S, B = K - A * S;
    static constexpr int W_IN = (TW - 1) * S + K;
    static constexpr int D_IN = (TD - 1) * S + K;
    static constexpr int D_RS = ((D_IN + 3 + 3) / 4) * 4;
    static constexpr int VPR = D_RS / 4;
    static constexpr int NBF = TW + A - 1;
    static constexpr int NB = B > 0 ? TW + A : NBF;
    static constexpr int NFI = NB * VPR;
    static constexpr int NT = ((NFI + 31) / 32) * 32;
};

template <int K, int S, int TW, int TD, int HC>
__global__ void __launch_bounds__(BlkCfg<K, S, TW, TD>::NT) pool_blkh(
    const float* __restrict__ in, float* __restrict__ out,
    int Hc, int Wc, int Dc, int Pc, index_t W, index_t D, int Ho, int Wo, int Do) {
    using C = BlkCfg<K, S, TW, TD>;
    constexpr int A = C::A, B = C::B, W_IN = C::W_IN, D_RS = C::D_RS, VPR = C::VPR;
    constexpr int NBF = C::NBF, NB = C::NB, NFI = C::NFI, NT = C::NT;
    constexpr int NWI = TW * VPR;
    constexpr int Q = 4, TPR = TD / Q, NDT = TW * TPR;
    // LDS.128 phases are 8 lanes: let the lane-fast index be the one whose float4
    // stride is odd (t: Q*S/4 float4s; ow: VPR float4s) so the 8 lanes hit 8 bank groups.
    constexpr bool T_FAST = ((Q * S / 4) & 1) == 1;
    constexpr int NHB = HC + A - 1 + (B > 0 ? 1 : 0);
    static_assert(B < S && TD % Q == 0 && (Q * S) % 4 == 0 && (TD * S) % 4 == 0, "blk layout");
    static_assert(NDT <= NT && NFI <= NT, "one fill item per thread");
    static_assert((TPR - 1) * Q * S + ((3 + (Q - 1) * S + K + 3) / 4) * 4 <= D_RS,
                  "vec D-max run must stay inside the smem row");
    __shared__ float4 bfull[NBF * VPR];
    __shared__ float4 bpre[(B > 0 ? NB : 1) * VPR];
    __shared__ __align__(16) float wred[TW * D_RS];

    const float ninf = __int_as_float(0xff800000);
    const float4 ninf4 = make_float4(ninf, ninf, ninf, ninf);
    const int tid = threadIdx.x;
    const int do0 = blockIdx.x * TD, wo0 = blockIdx.y * TW, ho0 = blockIdx.z * HC;
    const int d0c = do0 * S - Pc, w0c = wo0 * S - Pc, h0c = ho0 * S - Pc;
    const int dsh = d0c & 3;
    const int dal = d0c - dsh;

    // This thread's fill item: block jf, float4 column cf; plane-relative offsets.
    const int jf = tid / VPR, cf = tid - jf * VPR;
    int off[S];
#pragma unroll
    for (int e = 0; e < S; ++e) {
        const int rr = jf * S + e, wc = w0c + rr, dcc = dal + 4 * cf;
        off[e] = (tid < NFI && rr < W_IN && wc >= 0 && wc < Wc && dcc >= 0 && dcc < Dc)
                     ? static_cast<int>(index_t(wc) * D + dcc) : -1;
    }
    // Load first, reduce only on the next iteration: independent loads for every
    // (H plane, W row) expose S times the parent's per-thread memory parallelism.
    float4 buf[S * S];
    float4 hist[A][S];
#pragma unroll
    for (int a = 0; a < A; ++a) {
#pragma unroll
        for (int ew = 0; ew < S; ++ew) hist[a][ew] = ninf4;
    }
    auto load = [&](int hc) {
#pragma unroll
        for (int eh = 0; eh < S; ++eh) {
            const int h = hc + eh;
            const bool hv = h >= 0 && h < Hc;
            const float* base = in + (hv ? index_t(h) * W * D : index_t(0));
#pragma unroll
            for (int ew = 0; ew < S; ++ew)
                buf[eh * S + ew] = (hv && off[ew] >= 0)
                    ? __ldg(reinterpret_cast<const float4*>(base + off[ew])) : ninf4;
        }
    };

    // D-max / output ownership: ow row, 4 consecutive od starting at Q*t.
    const int ow = T_FAST ? tid / TPR : tid % TW;
    const int tq = T_FAST ? tid - (tid / TPR) * TPR : tid / TW;

    load(h0c);
    for (int hb = 0; hb < NHB; ++hb) {
        constexpr int DELAY = A - 1 + (B > 0 ? 1 : 0);
        const int jh = hb - DELAY;
        const bool emit = jh >= 0;
        float4 hwin[S];
#pragma unroll
        for (int ew = 0; ew < S; ++ew) {
            float4 full = buf[ew];
            float4 prefix = ninf4;
#pragma unroll
            for (int eh = 1; eh < S; ++eh) {
                if constexpr (B > 0) { if (eh == B) prefix = full; }
                full = nan_max4(full, buf[eh * S + ew]);
            }
            float4 m = B > 0 ? prefix : full;
            if (emit) {
                if constexpr (B > 0) {
                    // hist is oldest-to-newest; fixed indices keep it in registers.
#pragma unroll
                    for (int a = 0; a < A; ++a)
                        m = nan_max4(m, hist[a][ew]);
                } else {
#pragma unroll
                    for (int a = 1; a < A; ++a)
                        m = nan_max4(m, hist[a][ew]);
                }
            }
            hwin[ew] = m;
#pragma unroll
            for (int a = 0; a < A - 1; ++a) hist[a][ew] = hist[a + 1][ew];
            hist[A - 1][ew] = full;
        }
        if (emit && tid < NFI) {
            float4 m = hwin[0];
#pragma unroll
            for (int ew = 1; ew < S; ++ew) {
                if constexpr (B > 0) {
                    if (ew == B && jf >= A) bpre[jf * VPR + cf] = m;
                }
                m = nan_max4(m, hwin[ew]);
            }
            if (jf < NBF) bfull[jf * VPR + cf] = m;
        }
        if (hb + 1 < NHB) load(h0c + (hb + 1) * S);
        if (!emit) continue;  // CTA-uniform warmup; no shared-memory users yet.
        __syncthreads();

#pragma unroll
        for (int w = tid; w < NWI; w += NT) {
            const int r = w / VPR, c = w - r * VPR;
            float4 m = bfull[r * VPR + c];
#pragma unroll
            for (int a = 1; a < A; ++a) m = nan_max4(m, bfull[(r + a) * VPR + c]);
            if constexpr (B > 0) m = nan_max4(m, bpre[(r + A) * VPR + c]);
            *reinterpret_cast<float4*>(wred + r * D_RS + 4 * c) = m;
        }
        __syncthreads();

        if (tid < NDT) {
            const float* src = wred + ow * D_RS + tq * (Q * S);
            float res[Q];
            switch (dsh) {
                case 0: dmax_vec_run<K, S, Q, 0>(src, res); break;
                case 1: dmax_vec_run<K, S, Q, 1>(src, res); break;
                case 2: dmax_vec_run<K, S, Q, 2>(src, res); break;
                default: dmax_vec_run<K, S, Q, 3>(src, res); break;
            }
            if (jh < HC && (ho0 + jh) < Ho) {
                const int wo = wo0 + ow, dout = do0 + tq * Q;
                if (wo < Wo) {
                    float* dst = out + (index_t(ho0 + jh) * Wo + wo) * Do + dout;
                    if (dout + 0 < Do) dst[0] = res[0];
                    if (dout + 1 < Do) dst[1] = res[1];
                    if (dout + 2 < Do) dst[2] = res[2];
                    if (dout + 3 < Do) dst[3] = res[3];
                }
            }
        }
    }
}

// r69 per-plane block kernel (one H plane in flight + shared H ring). Platform-measured
// faster than the S-plane prefetch variant (pool_blkh) for K7S3 and K4S4; pool_blkh
// wins only for K3S2, so launch_stream dispatches per window geometry.
template <int K, int S, int TW, int TD, int HC>
__global__ void __launch_bounds__(BlkCfg<K, S, TW, TD>::NT) pool_blk(
    const float* __restrict__ in, float* __restrict__ out,
    int Hc, int Wc, int Dc, int Pc, index_t W, index_t D, int Ho, int Wo, int Do) {
    using C = BlkCfg<K, S, TW, TD>;
    constexpr int A = C::A, B = C::B, W_IN = C::W_IN, D_RS = C::D_RS, VPR = C::VPR;
    constexpr int NBF = C::NBF, NB = C::NB, NFI = C::NFI, NT = C::NT;
    constexpr int NWI = TW * VPR;
    constexpr int Q = 4, TPR = TD / Q, NDT = TW * TPR;
    constexpr bool T_FAST = ((Q * S / 4) & 1) == 1;
    constexpr int NPL = (HC - 1) * S + K;
    static_assert(B < S && TD % Q == 0 && (Q * S) % 4 == 0 && (TD * S) % 4 == 0, "blk layout");
    static_assert(NDT <= NT && NFI <= NT, "one fill item per thread");
    static_assert((TPR - 1) * Q * S + ((3 + (Q - 1) * S + K + 3) / 4) * 4 <= D_RS,
                  "vec D-max run must stay inside the smem row");
    __shared__ float4 bfull[NBF * VPR];
    __shared__ float4 bpre[(B > 0 ? NB : 1) * VPR];
    __shared__ __align__(16) float wred[TW * D_RS];
    __shared__ float4 ring[K * NDT];

    const float ninf = __int_as_float(0xff800000);
    const float4 ninf4 = make_float4(ninf, ninf, ninf, ninf);
    const int tid = threadIdx.x;
    const int do0 = blockIdx.x * TD, wo0 = blockIdx.y * TW, ho0 = blockIdx.z * HC;
    const int d0c = do0 * S - Pc, w0c = wo0 * S - Pc, h0c = ho0 * S - Pc;
    const int dsh = d0c & 3;
    const int dal = d0c - dsh;

    const int jf = tid / VPR, cf = tid - jf * VPR;
    int off[S];
#pragma unroll
    for (int e = 0; e < S; ++e) {
        const int rr = jf * S + e, wc = w0c + rr, dcc = dal + 4 * cf;
        off[e] = (tid < NFI && rr < W_IN && wc >= 0 && wc < Wc && dcc >= 0 && dcc < Dc)
                     ? static_cast<int>(index_t(wc) * D + dcc) : -1;
    }
    float4 buf[S];
    auto load = [&](int hc) {
        const bool hv = hc >= 0 && hc < Hc;
        const float* base = in + (hv ? index_t(hc) * W * D : index_t(0));
#pragma unroll
        for (int e = 0; e < S; ++e)
            buf[e] = (hv && off[e] >= 0) ? __ldg(reinterpret_cast<const float4*>(base + off[e]))
                                         : ninf4;
    };

    const int ow = T_FAST ? tid / TPR : tid % TW;
    const int tq = T_FAST ? tid - (tid / TPR) * TPR : tid / TW;

    load(h0c);
    for (int p = 0; p < NPL; ++p) {
        if (tid < NFI) {
            float4 m = buf[0];
#pragma unroll
            for (int e = 1; e < S; ++e) {
                if constexpr (B > 0) {
                    if (e == B && jf >= A) bpre[jf * VPR + cf] = m;
                }
                m = nan_max4(m, buf[e]);
            }
            if (jf < NBF) bfull[jf * VPR + cf] = m;
        }
        if (p + 1 < NPL) load(h0c + p + 1);
        __syncthreads();

#pragma unroll
        for (int w = tid; w < NWI; w += NT) {
            const int r = w / VPR, c = w - r * VPR;
            float4 m = bfull[r * VPR + c];
#pragma unroll
            for (int a = 1; a < A; ++a) m = nan_max4(m, bfull[(r + a) * VPR + c]);
            if constexpr (B > 0) m = nan_max4(m, bpre[(r + A) * VPR + c]);
            *reinterpret_cast<float4*>(wred + r * D_RS + 4 * c) = m;
        }
        __syncthreads();

        if (tid < NDT) {
            const float* src = wred + ow * D_RS + tq * (Q * S);
            float res[Q];
            switch (dsh) {
                case 0: dmax_vec_run<K, S, Q, 0>(src, res); break;
                case 1: dmax_vec_run<K, S, Q, 1>(src, res); break;
                case 2: dmax_vec_run<K, S, Q, 2>(src, res); break;
                default: dmax_vec_run<K, S, Q, 3>(src, res); break;
            }
            ring[(p % K) * NDT + tid] = make_float4(res[0], res[1], res[2], res[3]);
            const int q = p - (K - 1);
            const int jh = q / S;
            if (q >= 0 && (q - jh * S) == 0 && jh < HC && (ho0 + jh) < Ho) {
                float4 h = ninf4;
#pragma unroll
                for (int k = 0; k < K; ++k) h = nan_max4(h, ring[((jh * S + k) % K) * NDT + tid]);
                const int wo = wo0 + ow, dout = do0 + tq * Q;
                if (wo < Wo) {
                    float* dst = out + (index_t(ho0 + jh) * Wo + wo) * Do + dout;
                    if (dout + 0 < Do) dst[0] = h.x;
                    if (dout + 1 < Do) dst[1] = h.y;
                    if (dout + 2 < Do) dst[2] = h.z;
                    if (dout + 3 < Do) dst[3] = h.w;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Compact S == 1, DL == 1 with g == 2, r == 0 (e.g. K5 S2 d2): sampled coordinates are
// the even ones on every axis. Replaces pool_stream's scalar stride-2 fill, scalar
// D/W-max and shared H ring:
//  * fill: one 16B-aligned float4 global load yields 2 compact D columns (x, z); the
//    skipped odd elements sit in the same DRAM sectors the scalar loads fetched anyway.
//    Stored as float2 into raw[W_IN][D_RS] (column c = compact d dal + c, dal % 4 == 0).
//  * D-max: one thread per 4 consecutive dred entries, 3 LDS.128 (dmax_vec_run, S = 1).
//  * W-max: one thread per (ow, 4 od): K LDS.128 down dred rows.
//  * H-max: sliding window of the last K-1 planes in private registers (no ring).
// Per plane: STS raw -> prefetch next plane -> sync -> D-max -> sync -> W-max/H/store.
// raw is last read by D-max(p) before sync 2 of p; dred is last read by W-max(p) before
// sync 1 of p+1; hist is thread-private.
// ---------------------------------------------------------------------------
template <int K, int TW, int TD, int HC>
__global__ void __launch_bounds__(TW * TD / 4) pool_s1g2(
    const float* __restrict__ in, float* __restrict__ out,
    int Hc, int Wc, int Dc, int Pc, index_t W, index_t D, int Ho, int Wo, int Do) {
    constexpr int Q = 4, TPR = TD / Q, NT = TW * TPR;
    constexpr int W_IN = TW + K - 1, D_IN = TD + K - 1;
    constexpr int D_RS = ((D_IN + 3 + 3) / 4) * 4;
    constexpr int NPR = D_RS / 2;              // float2 (= one global float4) per row
    constexpr int NV = W_IN * NPR;
    constexpr int NLD = (NV + NT - 1) / NT;
    constexpr int NDI = W_IN * TPR;            // D-max items (4 dred entries each)
    constexpr int NPL = HC + K - 1;
    static_assert(TD % Q == 0 && D_RS % 4 == 0, "s1g2 layout");
    static_assert((TPR - 1) * Q + ((3 + (Q - 1) + K + 3) / 4) * 4 <= D_RS,
                  "vec D-max run must stay inside the smem row");
    __shared__ __align__(16) float raw[W_IN * D_RS];
    __shared__ __align__(16) float dred[W_IN * TD];

    const float ninf = __int_as_float(0xff800000);
    const float4 ninf4 = make_float4(ninf, ninf, ninf, ninf);
    const int tid = threadIdx.x;
    const int do0 = blockIdx.x * TD, wo0 = blockIdx.y * TW, ho0 = blockIdx.z * HC;
    const int d0c = do0 - Pc, w0c = wo0 - Pc, h0c = ho0 - Pc;
    const int dsh = d0c & 3;                   // CTA-invariant (TD % 4 == 0)
    const int dal = d0c - dsh;

    // Compact (wc, dcc) -> global (2*wc, 2*dcc); dcc even and Dc even, so a pair is
    // entirely inside [0, Dc) or entirely outside.
    int off[NLD];
#pragma unroll
    for (int i = 0; i < NLD; ++i) {
        const int idx = tid + i * NT;
        int o = -1;
        if (idx < NV) {
            const int wr = idx / NPR, pc = idx - wr * NPR;
            const int wc = w0c + wr, dcc = dal + 2 * pc;
            if (wc >= 0 && wc < Wc && dcc >= 0 && dcc < Dc)
                o = static_cast<int>(index_t(2 * wc) * D + 2 * dcc);
        }
        off[i] = o;
    }
    float4 buf[NLD];
    auto load = [&](int hc) {
        const bool hv = hc >= 0 && hc < Hc;
        const float* base = in + (hv ? index_t(2 * hc) * W * D : index_t(0));
#pragma unroll
        for (int i = 0; i < NLD; ++i)
            buf[i] = (hv && off[i] >= 0) ? __ldg(reinterpret_cast<const float4*>(base + off[i]))
                                         : ninf4;
    };

    const int ow = tid / TPR, tq = tid - (tid / TPR) * TPR;
    float4 hist[K - 1];
#pragma unroll
    for (int a = 0; a < K - 1; ++a) hist[a] = ninf4;

    load(h0c);
    for (int p = 0; p < NPL; ++p) {
#pragma unroll
        for (int i = 0; i < NLD; ++i) {
            const int idx = tid + i * NT;
            if (idx < NV) reinterpret_cast<float2*>(raw)[idx] = make_float2(buf[i].x, buf[i].z);
        }
        if (p + 1 < NPL) load(h0c + p + 1);  // in flight while this plane is reduced
        __syncthreads();

#pragma unroll
        for (int it = tid; it < NDI; it += NT) {
            const int wr = it / TPR, t = it - wr * TPR;
            const float* src = raw + wr * D_RS + t * Q;
            float res[Q];
            switch (dsh) {
                case 0: dmax_vec_run<K, 1, Q, 0>(src, res); break;
                case 1: dmax_vec_run<K, 1, Q, 1>(src, res); break;
                case 2: dmax_vec_run<K, 1, Q, 2>(src, res); break;
                default: dmax_vec_run<K, 1, Q, 3>(src, res); break;
            }
            *reinterpret_cast<float4*>(dred + wr * TD + t * Q) =
                make_float4(res[0], res[1], res[2], res[3]);
        }
        __syncthreads();

        const float4* dsrc = reinterpret_cast<const float4*>(dred + ow * TD + tq * Q);
        float4 m = dsrc[0];
#pragma unroll
        for (int k = 1; k < K; ++k) m = nan_max4(m, dsrc[k * (TD / 4)]);
        // Output jh = p-(K-1) covers planes jh..p = hist[0..K-2] (oldest first) + m.
        float4 h = m;
#pragma unroll
        for (int a = 0; a < K - 1; ++a) h = nan_max4(h, hist[a]);
#pragma unroll
        for (int a = 0; a < K - 2; ++a) hist[a] = hist[a + 1];
        hist[K - 2] = m;
        const int jh = p - (K - 1);
        if (jh >= 0 && jh < HC && (ho0 + jh) < Ho) {
            const int wo = wo0 + ow, dout = do0 + tq * Q;
            if (wo < Wo) {
                float* dst = out + (index_t(ho0 + jh) * Wo + wo) * Do + dout;
                if (dout + 0 < Do) dst[0] = h.x;
                if (dout + 1 < Do) dst[1] = h.y;
                if (dout + 2 < Do) dst[2] = h.z;
                if (dout + 3 < Do) dst[3] = h.w;
            }
        }
    }
}

int gcd_int(int a, int b) {
    while (b != 0) { const int t = a % b; a = b; b = t; }
    return a;
}

template <int K, int S, int DL, int TW, int TD, int HC>
bool launch_stream(const float* in, float* out, index_t H, index_t W, index_t D,
                   index_t Ho, index_t Wo, index_t Do, int stride, int padding, int dilation) {
    constexpr int NT = 256;
    const int g = gcd_int(stride, dilation);
    const int r = ((-padding) % g + g) % g;
    const int Pc = (padding + r) / g;
    auto compact = [&](index_t L) { return L > r ? (L - r + g - 1) / g : index_t(0); };
    const index_t gx = (Do + TD - 1) / TD, gy = (Wo + TW - 1) / TW, gz = (Ho + HC - 1) / HC;
    if (W * D > 2147483647LL || H > 2147483647LL || gy > 65535 || gz > 65535 ||
        gx > 2147483647LL) {
        return false;
    }
    // static_cast, not unsigned(gx): `dim3 grid(unsigned(gx), ...)` is the most vexing
    // parse (declares a function `grid`), which broke the <<<grid, NT>>> launches.
    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy),
                    static_cast<unsigned>(gz));
    // float4 plane fill needs contiguous compact D (g == 1), whole float4 rows
    // (D % 4 == 0) and a 16B-aligned base; otherwise use the scalar fill.
    const bool vec = g == 1 && (D % 4) == 0 &&
                     (reinterpret_cast<unsigned long long>(in) & 15ULL) == 0;
    if constexpr (S == 1 && DL == 1 && K == 5) {
        // Even-coordinate sampling (g == 2, r == 0): float4 loads give 2 compact columns.
        const bool vec2 = g == 2 && r == 0 && (D % 4) == 0 &&
                          (reinterpret_cast<unsigned long long>(in) & 15ULL) == 0;
        if (vec2) {
            pool_s1g2<K, TW, TD, HC><<<grid, TW * TD / 4>>>(
                in, out, int(compact(H)), int(compact(W)), int(compact(D)), Pc, W, D,
                int(Ho), int(Wo), int(Do));
            return true;
        }
    }
    if (vec) {
        if constexpr (S > 1 && DL == 1) {
            // g == 1 here, so r == 0 and compact coordinates equal the input ones.
            if constexpr (K == 3 && S == 2) {
                // K3S2: S-plane H-block prefetch measured 270 -> 224 us (r70).
                pool_blkh<K, S, TW, TD, HC><<<grid, BlkCfg<K, S, TW, TD>::NT>>>(
                    in, out, int(H), int(W), int(D), Pc, W, D, int(Ho), int(Wo), int(Do));
            } else {
                pool_blk<K, S, TW, TD, HC><<<grid, BlkCfg<K, S, TW, TD>::NT>>>(
                    in, out, int(H), int(W), int(D), Pc, W, D, int(Ho), int(Wo), int(Do));
            }
        } else {
            pool_stream<K, S, DL, TW, TD, HC, NT, true><<<grid, NT>>>(
                in, out, int(compact(H)), int(compact(W)), int(compact(D)), Pc, r, g,
                W, D, int(Ho), int(Wo), int(Do));
        }
    } else {
        pool_stream<K, S, DL, TW, TD, HC, NT, false><<<grid, NT>>>(
            in, out, int(compact(H)), int(compact(W)), int(compact(D)), Pc, r, g,
            W, D, int(Ho), int(Wo), int(Do));
    }
    return true;
}

// Dispatch on compact (K, S, DL); tiles are picked per window geometry, not per shape.
bool try_stream(const float* in, float* out, index_t H, index_t W, index_t D,
                index_t Ho, index_t Wo, index_t Do, int K, int stride, int padding, int dilation) {
    const int g = gcd_int(stride, dilation);
    const int S = stride / g, DL = dilation / g;
    if (DL != 1) return false;
#define KH_STREAM(KK, SS, TW, TD, HC) \
    launch_stream<KK, SS, 1, TW, TD, HC>(in, out, H, W, D, Ho, Wo, Do, stride, padding, dilation)
    // Small K: shorter H runs and narrower D tiles keep >=256 CTAs on compact
    // 128^3..170^3 domains (HC=64 left only 32..99 CTAs for 78 SMs).
    if (S == 1 && K == 2) return KH_STREAM(2, 1, 16, 32, 16);
    if (S == 1 && K == 3) return KH_STREAM(3, 1, 16, 32, 16);
    if (S == 1 && K == 5) return KH_STREAM(5, 1, 16, 64, 64);
    if (S == 2 && K == 3) return KH_STREAM(3, 2, 8, 32, 32);
    if (S == 3 && K == 7) return KH_STREAM(7, 3, 8, 32, 32);
    if (S == 4 && K == 4) return KH_STREAM(4, 4, 8, 32, 16);
#undef KH_STREAM
    return false;
}

// floor(numerator / stride) + 1, clamped for empty output axes.
index_t output_extent(size_t size, int kernel_size, int stride, int padding, int dilation) {
    const index_t numerator = index_t(size) + 2 * index_t(padding)
                           - index_t(dilation) * (kernel_size - 1) - 1;
    return numerator < 0 ? 0 : numerator / stride + 1;
}
} // namespace

extern "C" void solution(const float* input, int kernel_size, int stride, int padding, int dilation, float* output, size_t H, size_t W, size_t D) {
    if (kernel_size <= 0 || stride <= 0 || dilation <= 0 || padding < 0) return;
    const index_t Ho = output_extent(H, kernel_size, stride, padding, dilation);
    const index_t Wo = output_extent(W, kernel_size, stride, padding, dilation);
    const index_t Do = output_extent(D, kernel_size, stride, padding, dilation);
    if (Ho == 0 || Wo == 0 || Do == 0) return;
    if (try_stream(input, output, index_t(H), index_t(W), index_t(D), Ho, Wo, Do,
                   kernel_size, stride, padding, dilation)) {
        return;
    }
    const dim3 block(32, 8, 1); // Same contiguous-layout block shape as the seed.
    const index_t row_blocks = (Ho * Wo + block.y - 1) / block.y;
    const dim3 grid(static_cast<unsigned>((Do + block.x - 1) / block.x),
                    static_cast<unsigned>(row_blocks < 65535 ? row_blocks : 65535), 1);
    max_pool3d_single_out_frame<<<grid, block>>>(
        input, output, index_t(H), index_t(W), index_t(D), Ho, Wo, Do,
        kernel_size, stride, padding, dilation);
}
