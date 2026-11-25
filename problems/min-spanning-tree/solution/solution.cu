/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Adapted from rapidsai/raft, commit b74966fbea46a48021b2fdcc36889f9a123aeaeb:
 * cpp/include/raft/sparse/solver/detail/mst_kernels.cuh and mst_solver_inl.cuh.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Adaptive edge worklists: upper-triangle compaction replaces dense scans when
 * they fit the workspace; otherwise retain dense scans. Component minima,
 * deterministic edge ordering, union/find and color flattening are retained.
 */
#include <cuda_runtime.h>

namespace {
using U64 = unsigned long long;
constexpr int BLOCK = 256;

__global__ void init(int* parent, int* color, double* sums, size_t* counts,
                     size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    parent[i] = static_cast<int>(i);
    color[i] = static_cast<int>(i);
    sums[i] = 0.0;
    counts[i] = 0;
  }
}

// Atomic loads make concurrent union operations well-defined. Roots only
// decrease, so neither find nor the CAS retry loop can cycle.
__device__ int find_root(int x, int* parent) {
  for (;;) {
    const int next = atomicAdd(parent + x, 0);
    if (next == x) return x;
    x = next;
  }
}

__device__ bool join(int a, int b, int* parent) {
  for (;;) {
    a = find_root(a, parent);
    b = find_root(b, parent);
    if (a == b) return false;
    const int hi = a > b ? a : b;
    const int lo = a < b ? a : b;
    if (atomicCAS(parent + hi, hi, lo) == hi) return true;
  }
}

// All lanes participate even for partial rows. The counter is a reservation
// counter, not a publication flag: consumers run after this kernel completes.
__global__ void compact_edges(const float* A, U64* edges,
                              unsigned int* edge_count,
                              size_t capacity, size_t n) {
  const size_t row = blockIdx.x;
  const unsigned int lane = threadIdx.x & 31;
  for (size_t base = (row / BLOCK) * BLOCK; base < n; base += BLOCK) {
    const size_t col = base + threadIdx.x;
    const float w = col > row && col < n ? A[row * n + col] : 0.0f;
    const unsigned int mask = __ballot_sync(0xffffffffu, w > 0.0f);
    unsigned int offset = 0;
    if (lane == 0 && mask) offset = atomicAdd(edge_count, __popc(mask));
    offset = __shfl_sync(0xffffffffu, offset, 0);
    if (w > 0.0f) {
      const size_t slot = size_t(offset) + __popc(mask & ((1u << lane) - 1u));
      if (slot < capacity) {
        edges[slot] = (U64(__float_as_uint(w)) << 32) | U64(row * n + col);
      }
    }
  }
}

// Retain the narrow RAFT packed minimum for normal matrix sizes. The wide
// path separates weight and index minima, as in RAFT's portable wide path.
template <bool WIDE>
__global__ void scan_rows(const float* A, const int* color, U64* minimum,
                          U64* edge_min, size_t n, bool index_pass,
                          const U64* edges, const unsigned int* edge_count,
                          size_t capacity) {
  if (!WIDE && size_t(*edge_count) <= capacity) {
    const size_t count = *edge_count;
    for (size_t i = size_t(blockIdx.x) * BLOCK + threadIdx.x; i < count;
         i += size_t(gridDim.x) * BLOCK) {
      const U64 key = edges[i];
      const unsigned int id = static_cast<unsigned int>(key);
      const int a = color[size_t(id) / n];
      const int b = color[size_t(id) % n];
      if (a != b) {
        atomicMin(minimum + a, key);
        atomicMin(minimum + b, key);
      }
    }
    return;
  }
  // Overflow means the list is incomplete: rescan every row, never a prefix.
  __shared__ U64 partial[BLOCK];
  for (size_t row = blockIdx.x; row < n; row += gridDim.x) {
    const int component = color[row];
    U64 best = ~U64(0);
    for (size_t col = threadIdx.x; col < n; col += BLOCK) {
      const float w = A[row * n + col];
      if (w > 0.0f && component != color[col]) {
        const size_t u = row < col ? row : col;
        const size_t v = row < col ? col : row;
        const U64 id = U64(u) * n + v;
        // Positive finite FP32 weights have the same unsigned bit ordering.
        const unsigned int wk = __float_as_uint(w);
        U64 key;
        if (WIDE) {
          if (index_pass && U64(wk) != minimum[component]) continue;
          key = index_pass ? id : U64(wk);
        } else {
          key = (U64(wk) << 32) | id;
        }
        best = key < best ? key : best;
      }
    }
    partial[threadIdx.x] = best;
    __syncthreads();
    for (int stride = BLOCK / 2; stride; stride >>= 1) {
      if (threadIdx.x < stride) {
        const U64 other = partial[threadIdx.x + stride];
        if (other < partial[threadIdx.x]) partial[threadIdx.x] = other;
      }
      __syncthreads();
    }
    if (threadIdx.x == 0 && partial[0] != ~U64(0)) {
      atomicMin((WIDE && index_pass ? edge_min : minimum) + component, partial[0]);
    }
    __syncthreads();  // All readers finish before partial[] is reused next row.
  }
}

template <bool WIDE>
__global__ void select_join(const U64* minimum, const U64* edge_min,
                            const int* color, int* parent, double* sums,
                            size_t* counts, size_t n) {
  const size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= n || color[c] != static_cast<int>(c)) return;
  const U64 key = minimum[c];
  if (key == ~U64(0)) return;
  const U64 id = WIDE ? edge_min[c] : U64(static_cast<unsigned int>(key));
  const int u = static_cast<int>(id / n);
  const int v = static_cast<int>(id % n);
  const int other = color[u] == static_cast<int>(c) ? color[v] : color[u];
  // Mutual selection denotes the same undirected edge: process it once.
  const bool mutual = WIDE ? edge_min[other] == id : minimum[other] == key;
  if (mutual && c > size_t(other)) return;
  if (join(u, v, parent)) {
    const unsigned int wk = WIDE ? static_cast<unsigned int>(key)
                                 : static_cast<unsigned int>(key >> 32);
    sums[c] += double(__uint_as_float(wk));
    counts[c] += 1;
  }
}

__global__ void flatten(const int* parent, int* color, size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    int root = static_cast<int>(i);
    while (parent[root] != root) root = parent[root];
    color[i] = root;
  }
}

__global__ void finish(const double* sums, const size_t* counts,
                        float* result, size_t n) {
  // Only O(n) scalar work, once per invocation. Sum in double and round once.
  if (threadIdx.x == 0) {
    double total = 0.0;
    size_t edges = 0;
    for (size_t i = 0; i < n; ++i) {
      total += sums[i];
      edges += counts[i];
    }
    result[0] = (n <= 1 || edges == n - 1) ? float(total) : __uint_as_float(0x7f800000u);
  }
}

template <bool WIDE>
void run(const float* A, float* result, size_t n, int* parent, int* color,
         U64* minimum, U64* edge_min, double* sums, size_t* counts,
         U64* edges, unsigned int* edge_count, size_t capacity) {
  const unsigned int blocks = static_cast<unsigned int>((n + BLOCK - 1) / BLOCK);
  init<<<blocks, BLOCK>>>(parent, color, sums, counts, n);
  if (!WIDE) {
    cudaMemsetAsync(edge_count, 0, sizeof(unsigned int));
    compact_edges<<<static_cast<unsigned int>(n), BLOCK>>>(
        A, edges, edge_count, capacity, n);
  }
  const unsigned int scan_blocks = WIDE ? static_cast<unsigned int>(n)
      : static_cast<unsigned int>((capacity + BLOCK - 1) / BLOCK);
  // Each unfinished connected piece loses at least half its components per
  // Boruvka round. This bound needs no device-to-host convergence readback.
  for (size_t span = 1; span < n; span *= 2) {
    cudaMemsetAsync(minimum, 0xff, n * sizeof(U64));
    scan_rows<WIDE><<<scan_blocks, BLOCK>>>(
        A, color, minimum, edge_min, n, false, edges, edge_count, capacity);
    if (WIDE) {
      cudaMemsetAsync(edge_min, 0xff, n * sizeof(U64));
      scan_rows<true><<<static_cast<unsigned int>(n), BLOCK>>>(
          A, color, minimum, edge_min, n, true, edges, edge_count, capacity);
    }
    select_join<WIDE><<<blocks, BLOCK>>>(minimum, edge_min, color, parent,
                                        sums, counts, n);
    flatten<<<blocks, BLOCK>>>(parent, color, n);
  }
  finish<<<1, 1>>>(sums, counts, result, n);
}
}  // namespace

extern "C" void solution(const float* A, float* min_weight, size_t n) {
  if (n <= 1) {
    cudaMemsetAsync(min_weight, 0, sizeof(float));
    return;
  }
  // Invocation-local workspace contains no input/output cache.
  int *parent = nullptr, *color = nullptr;
  U64 *minimum = nullptr, *edge_min = nullptr;
  double* sums = nullptr;
  size_t* counts = nullptr;
  U64* edges = nullptr;
  unsigned int* edge_count = nullptr;
  cudaMalloc(reinterpret_cast<void**>(&parent), n * sizeof(int));
  cudaMalloc(reinterpret_cast<void**>(&color), n * sizeof(int));
  cudaMalloc(reinterpret_cast<void**>(&minimum), n * sizeof(U64));
  cudaMalloc(reinterpret_cast<void**>(&edge_min), n * sizeof(U64));
  cudaMalloc(reinterpret_cast<void**>(&sums), n * sizeof(double));
  cudaMalloc(reinterpret_cast<void**>(&counts), n * sizeof(size_t));
  if (n <= 65536) {
    const size_t all_edges = n * (n - 1) / 2;
    const size_t capacity = all_edges < 16 * n ? all_edges : 16 * n;
    cudaMalloc(reinterpret_cast<void**>(&edges), capacity * sizeof(U64));
    cudaMalloc(reinterpret_cast<void**>(&edge_count), sizeof(unsigned int));
    run<false>(A, min_weight, n, parent, color, minimum, edge_min, sums, counts,
               edges, edge_count, capacity);
  } else {
    run<true>(A, min_weight, n, parent, color, minimum, edge_min, sums, counts,
              nullptr, nullptr, 0);
  }
  cudaFree(edges);
  cudaFree(edge_count);
  cudaFree(parent);
  cudaFree(color);
  cudaFree(minimum);
  cudaFree(edge_min);
  cudaFree(sums);
  cudaFree(counts);
}
