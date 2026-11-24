# Schedule v2：warp 角色、N-stage 流水线与具名 barrier

v1 的 schedule 只是一份**声明**：agent 写 JSON 说明打算怎么调度，CUDA 仍然全部手写，工具只检查 JSON 自身是否自洽。
v2 借鉴 CAKE IR 论文（agent 写调度，编译器生成机械细节）的核心做法，但只做收益最高的一层：
**agent 声明谁搬、谁算、几个 stage、交接哪些 buffer；最容易写错的同步协议由 `harness/pipeline.py` 生成，源码必须调用生成的 helper。**
完整的"IR 即程序"没有做：kernel 主体（tile 怎么算、wgmma 怎么发）仍由 agent 手写。

## 1. 基础概念

**warp 分工（warp specialization）**：一个 CTA 里的 warp 不再做同样的事。一部分 warp 只负责把数据从 HBM 搬进 shared memory（producer），另一部分只负责计算（consumer）。搬运和计算因此可以重叠。

**ring buffer / stage**：shared memory 里开 S 个槽（stage）。第 `it` 轮数据放在槽 `it % S`。producer 可以领先 consumer 最多 S 轮。S 越大，能同时在路上的字节越多，越能盖住访存延迟，但占的 smem 越多。

**mbarrier 与 phase 位**：每个槽配两个硬件 barrier：
- `full[s]`：数据已到，consumer 可读。TMA 拷贝完成时由硬件按字节数（`expect_tx` / `complete_tx`）自动完成这一 phase。
- `empty[s]`：consumer 已读完，producer 可以覆盖。每个 consumer warp 读完后 arrive 一次。

barrier 每完成一次，phase 计数加一。等待时只传 phase 的奇偶位（parity）：`try_wait.parity P` 在"奇偶为 P 的那个 phase 已完成"时返回真。
同一个槽每 S 轮被复用一次，所以第 `it` 轮对应的 parity 是 `(it / S) & 1`。producer 等 `empty` 时要用相反的奇偶，`((it / S) & 1) ^ 1`。全新的 barrier 被当作"上一 phase（奇数）已完成"，这样前 S 轮 producer 不用等。
**这一位翻转是手写流水线最常见的 bug**：忘了翻转会让 producer 永远等不到，翻错方向会让 consumer 读到上一轮的旧数据。

**setmaxnreg**：Hopper 允许一个 warpgroup（4 个 warp）在运行时把寄存器还给 SM（`.dec`），或申请更多（`.inc`）。producer 几乎不用寄存器，可以降到 24–40；计算 warpgroup 拿到 232–240 后能放下更大的累加器 tile。
寄存器文件分 4 个子分区，warp 平均分布在子分区上。所以 `__launch_bounds__(T, B)` 下 ptxas 实际给的上限是 `16384 / (32 × ceil(warps×B/4))`，向下取整到 8 的倍数。例如 384 线程、1 CTA → 168。lowering 输出的 `KH_REG_BASELINE` 就按这个公式算，并据此决定 `.inc` 还是 `.dec`。

**具名 barrier（named barrier）**：`__syncthreads()` 用的是 0 号 barrier，要求全 CTA 到齐。warp 分工后 producer 不参与 epilogue，此时只能让部分 warp 同步：`bar.sync id, count`。ID 1..15，count 必须是参与线程数。

## 2. JSON 格式

```jsonc
{
  "version": 2,
  "algorithm": { ... 同 v1 ... },
  "tile": [128, 128, 64],
  "block": [384, 1, 1],
  "roles": {                                   // 按声明顺序占连续的 warp
    "load": {"warpgroups": 1, "regs": 40},     // 也可写 {"warps": 1}，或 v1 的整数
    "mma":  {"warpgroups": 2, "regs": 232}
  },
  "ctas_per_sm": 1,                            // 可选，默认 1；用于寄存器、smem 预算和 KH_LAUNCH_BOUNDS
  "buffers": {}, "edges": [],                  // 不进流水线的 buffer 仍按 v1 写 ready/reuse 边
  "pipelines": {
    "kv": {"stages": 4, "producer": "load", "consumer": "mma", "copy": "tma",
           "buffers": {"K": 16384, "V": 16384}}  // 每个 stage 每个 buffer 的字节数
  },
  "named_barriers": {"epi": ["mma"]}           // 可选
}
```

流水线里的 buffer 不再写 `slots/writer/readers/edges`：这些从 pipeline 推出来。`copy` 可以是 `tma`（一个线程发 TMA，按字节完成），或 `cp_async`（producer 全体线程发 16B `cp.async`，用 `cp.async.mbarrier.arrive.noinc` 完成）。

## 3. 生成了什么（`@parameters` 段）

| 生成物 | 用法 |
|---|---|
| `KH_THREADS`、`KH_LAUNCH_BOUNDS`、`KH_REG_BASELINE` | kernel 写成 `__global__ void KH_LAUNCH_BOUNDS k(...)` |
| `kh_role_<r>()`、`kh_role_<r>_tid()`、`kh_warp_id()`、`kh_lane_id()` | `if (kh_role_load()) {...} else if (kh_role_mma()) {...}` |
| `KH_SETMAXNREG_<r>()` | 角色分支开头调用；只在 sm_90a 生效，普通 sm_90 构建下为空操作 |
| `KH_NBAR_<b>_SYNC()` / `_ARRIVE()` | 部分 warp 同步 |
| `struct KH_PIPE_<p>` | 见下 |
| `kh_encode_tensor_map(...)` | host 端编码 TMA 描述符（经 runtime 取 driver 入口，不需链接 libcuda） |

`KH_PIPE_<p>` 的接口（`it` 是从 0 开始的同一个轮次计数，producer 和 consumer 各自维护）：

```cpp
extern __shared__ unsigned char raw[];
auto& s = KH_PIPE_kv::storage(raw);           // 1024B 对齐，launch 时动态 smem = KH_PIPE_kv::smem_bytes
KH_PIPE_kv::init(s);                          // 全 CTA 调用一次，内含 __syncthreads
// producer（tma：只让一个线程做）
KH_PIPE_kv::producer_acquire(s, it);          // 等 empty，并给 full 设 expect_tx = 本 stage 总字节
KH_PIPE_kv::load_K(s, it, &map_k, /*byte_offset*/0, c0, c1);   // 1..5 维坐标，最内维在前
// producer（cp_async：producer 全体线程）
KH_PIPE_kv::copy16_K(s, it, byte_offset, gptr, pred); KH_PIPE_kv::producer_commit(s, it);
// consumer（consumer 角色全体线程）
KH_PIPE_kv::consumer_wait(s, it);
const unsigned char* k = KH_PIPE_kv::K(s, it);
...                                           // wgmma 读 smem 时：先 wgmma.wait_group 再 release
KH_PIPE_kv::consumer_release(s, it);
```

注意：TMA 的 `tx_bytes` 是本 stage 所有 buffer 字节之和。一个 stage 里每个 buffer 都必须装满（可以拆成多个 box，用 `byte_offset` 拼接），少装会让 `full` 永远不完成。

## 4. 检查了什么

静态（`python -m harness.preflight --check-only`，驱动在评测前也会跑）：
- 角色把 CTA 的 warp 正好分完；带 `regs` 的角色必须按 warpgroup 对齐；Σ 线程 × 寄存器 ≤ 65536 / `ctas_per_sm`。
- smem：每 CTA ≤ 227 KiB；`ctas_per_sm × (总量 + 1 KiB 保留)` ≤ 228 KiB。超过 48 KiB 时源码必须调用 `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`。
- TMA 槽是 128B 的倍数（槽地址按 1024B 对齐，128B swizzle 合法）；cp.async 槽是 16B 的倍数。
- **声明与代码绑定**：一旦用了 pipeline、具名 barrier 或 regs，`@end-schedule` 之后的源码（去掉注释）不得出现手写的 `mbarrier.*`、`bar.sync/arrive`、`setmaxnreg`、`cp.async.bulk`、`cp.async.mbarrier`、`cuda::barrier/pipeline`。每个 pipeline 的 `init/producer_acquire/consumer_wait/consumer_release`（cp_async 还有 `producer_commit`）和每个 buffer 的填充调用都必须出现，且按文本顺序 init → acquire → fill、wait → release；producer/consumer 角色分支都要出现。声明了 regs 的角色必须调用 `KH_SETMAXNREG_<r>()`，kernel 要带 `KH_LAUNCH_BOUNDS`。
- 协议本身：`tests/test_pipeline.py` 用显式状态模型穷举 1 个 TMA producer、异步落地事件和多个 consumer warp 的所有交错，验证生成的 parity/stage 规则既不会"读到旧数据/覆盖正在读的槽"，也不会死锁；同时验证三类手写错误（忘翻 empty parity、full parity 反了、consumer 槽下标差一）都会被抓到。

建议（不阻断，出现在 `advisories` 和反馈里）：
- Little 定律：要盖住 HBM 延迟，每个 SM 在路上的字节 ≈ 延迟 × 每 SM 带宽 ≈ 800 ns × 51.6 B/ns ≈ 41 KB。`stages × 每 stage 字节 × ctas_per_sm` 不够时给出建议 stage 数。800 ns 是暂定值，计算受限的 kernel 不一定需要满足。

不检查（需要运行时验证）：循环里 `it` 是否真的逐一递增、坐标是否正确、wgmma 是否在 release 前完成、producer 是否每轮都装满。这些靠 reference 对拍、`compute-sanitizer --tool synccheck/racecheck` 和真机测量。

## 5. 种子与适用范围

- `problems/gemm-relu/seeds/tma_pipeline.cu`：fp32 GEMM + bias + ReLU，warp 0 发 TMA（128B swizzle），8 个 math warp 做 FMA，3 stage。用来展示格式；它不用 tensor core，速度不是重点。已在 nvcc 13.5 上编译到 sm_90a（无 spill），并用 NumPy 模拟 TMA swizzle 验证了下标；**尚未在 GPU 上运行**。
- 主要受益题：`sink_attention`、`batch_invariant_gqa`、`fp8_moe` 这类 TMA + wgmma + warp 分工的流水线。`swiglu_bwd` 这类逐元素题和大概率访存受限的 `isa_indexer` 用不上，按 roofline 做向量化和合并访存更直接。
- v1 schedule 完全兼容，旧解无需改动。
