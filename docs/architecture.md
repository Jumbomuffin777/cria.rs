# cria.rs — Architecture & Technical Specification

> **Status:** `v0.1` confirmed & locked (`cubecl = "=0.11.4"`, `cubek = "=0.3.1"`, primary target `Qwen4-35B-A3B`, initial backends `cuda` LLVM→NVPTX + `vulkan` `wgpu-spirv`).

This document captures:
1. The verified **CubeCL / CubeK** crate ecosystem audit (as of December 2026).
2. The **Cargo workspace layout** and acyclic dependency DAG.
3. The declarative **`cria-recipes` TOML schemas** (Model Graph with `Qwen4-35B-A3B` primary, OCP Quantization, Hardware & Multi-GPU).
4. The canonical **OCP Microscaling `.cria` binary bundle layout**.
5. The **4-phase milestone plan (`v0.1`–`v0.4`)** with concrete verification and benchmark gates (including v0.2 PLE/n-gram `mmap` offload and the 2-layer synthetic Qwen4 CI fixture).

---

## 1. Verified CubeCL & CubeK Ecosystem Audit (Dec 2026)

### 1.1 Locked Version Pin

| Crate | Locked Pin | Prerelease Watchlist | Notes |
|-------|-----------|----------------------|-------|
| `cubecl` | **`=0.11.4`** | `0.12.0-pre.4` | `edition = "2024"`, MSRV `rust-version = "1.95"` (verified host: `rustc 1.100.0`) |
| `cubek` | **`=0.3.1`** | `0.4.0-pre.4` | Requires `cubecl = "^0.11.1"`; includes `cubek-matmul`, `cubek-quant`, `cubek-attention`, `cubek-reduce`, `cubek-std`, `cubek-tile` |

> **Prerelease Watchlist (`0.12.0-pre.4` / `0.4.0-pre.4`):** The upcoming `0.12`/`0.4` cycle adds `cubek-rms-norm`, `cubek-swiglu`, `cubek-microkernel`, and `cubek-compose`, and renames the `metal-native` feature flag to `metal`. `cria-kernels` isolates CubeCL/CubeK behind internal traits so upgrading to stable `0.12`/`0.4` later is low-friction.

### 1.2 Exact `cubecl 0.11.4` Feature Flags

The first backends were **`cuda` (LLVM → NVPTX)** and **`vulkan` (`wgpu-spirv`)**. Since then, **`metal` (`wgpu-msl`)** runs on Apple silicon.

| Feature Flag | Underlying Crate / Path | Notes |
|--------------|-------------------------|-------|
| `cuda` | `cubecl-cuda` | Defaults to **`CudaBackend::Llvm`** (lowers `pliron` → LLVM NVPTX via `tracel-llvm-bundler`). Uses `cudarc 0.19.6` with `fallback-dynamic-loading` (`nvcuda.dll` / `libcuda.so`). **Does not require `nvcc` or CUDA Toolkit on `PATH`.** |
| `cuda-cpp` | `cubecl-cuda/cpp` | Opts into CUDA C++ transpilation + NVRTC (requires CUDA Toolkit headers/NVRTC; used for C++ backend scaled MMA / custom CUDA C++ hooks). |
| `cuda-ptx-wmma` | `cubecl-cuda/ptx-wmma` | Enables PTX WMMA path. |
| `hip` / `rocm` | `cubecl-hip` | AMD ROCm/HIP runtime (`hip-cpp` and `hip-rocwmma` sub-flags). |
| `vulkan` | alias for `wgpu-spirv` | `cubecl-wgpu` + `spirv` via `wgpu 30` + `ash`. The kernels need subgroups of at least eight lanes, and a row of a cube is as wide as the smallest subgroup, up to 32. NVIDIA, AMD and [Intel Arc](intel-arc.md) have been checked. `cria` refuses devices with fewer lanes. |
| `metal` | alias for `wgpu-msl` | `cubecl-wgpu` + `cubecl-cpp`, which writes kernels in Metal's own language for `wgpu 30`. Apple silicon always has 32 lanes. [Checked on an M5 Max](apple-metal.md). |
| `metal-native` | `cubecl-metal` | Direct Apple Metal runtime without `wgpu` overhead (renamed to `metal` in `0.12`). |
| `webgpu` / `wgpu` | `cubecl-wgpu` | WebGPU / wgpu backend. |
| `cpu` | `cubecl-cpu` | LLVM JIT CPU runtime — useful as kernel oracle / CI test runner, **not** used for Tier-2 RAM MoE overflow (our dedicated native SIMD runner handles that). |
| `persistence` | `cubecl-runtime/persistence` | SQLite-backed autotune and compiled-kernel cache persistence. |
| `stdlib` | `cubecl-std` | CubeCL standard library helpers. |
| `template` | `cubecl-core/template` | Template utilities. |
| `autotune-checks` | `cubecl-runtime/autotune-checks` | Autotune correctness verification. |
| `tracing` | `cubecl-*/tracing` | Structured instrumentation spans. |

**Crate Feature Hygiene Rule:**
- `cria-kernels` depends on `cubecl` with `default-features = false, features = ["std", "stdlib"]` (zero runtime crates linked).
- Only `cria-cli` (and integration test binaries) enable hardware runtime features (`cuda`, `vulkan`, `metal`, `hip`, `metal-native`, `cpu`). The first three also turn on `gpu`, which stands for everything that needs a device.

**Dev Build Optimization Rule:**
Set compiler-crate overrides in the workspace `Cargo.toml` so debug-mode JIT kernel compilation stays fast during tests:
```toml
[profile.dev.package.pliron]
opt-level = 3
[profile.dev.package.pliron-llvm]
opt-level = 3
[profile.dev.package.cubecl-opt]
opt-level = 3
[profile.dev.package.cubecl-llvm]
opt-level = 3
[profile.dev.package.naga]
opt-level = 3
```

**Verified Primary Development Host:**
- **GPU:** NVIDIA GeForce RTX 4090 (SM 8.9, 24,564 MiB VRAM, `nvcuda.dll` present, Vulkan 1.4.357, no `nvcc` on `PATH`)
- **CPU:** Intel Core i9-13900KF (24C / 32T)
- **RAM:** 63.8 GB
- **NVMe:** Lexar SSD NM790 4TB + Fanxiang S500Pro 1TB
- **Rust:** `rustc 1.100.0` / `cargo 1.100.0` (`x86_64-pc-windows-msvc`)

### 1.3 Multi-Device Context Handling, Graph Capture & Collectives

- **Runtime-agnostic device IDs** (`cubecl_runtime::device`):
  - `CudaDevice::new(idx)`
  - `AmdDevice::new(idx)`
  - `MetalDevice::{DiscreteGpu, IntegratedGpu}(idx)`
  - `WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(idx)).on(WgpuBackend::Vulkan)`
  - `CpuDevice`
- **Actor-isolated `Client`:** Each device obtains a `Client` (`DeviceHandle<dyn Server>`) with explicit stream routing (`StreamId`, `set_stream`), capability probing (`DeviceProperties`), and **Graph Capture** (`Client::start_capture()` / `stop_capture() -> Graph`, `Graph::replay()`).
- **Collectives Portability:** `Client::all_reduce` / `send` / `recv` in `cubecl-cuda 0.11.4` rely on NCCL over a dedicated `comm_stream` (Linux CUDA only; `cubecl-wgpu` has no built-in collective server). `cria-kernels` defines a `CollectiveTransport` trait with:
  1. `CubeClNativeCollective` — NCCL (Linux CUDA) / RCCL (Linux HIP).
  2. `CudaP2pCollective` — Optional direct CUDA peer copy where P2P is available.
  3. `PinnedHostRingCollective` — Universal portable fallback via pinned host staging buffers (works on Windows, Vulkan, Metal, asymmetric VRAM, and mixed-vendor rigs).

### 1.4 `comptime!`, Cooperative Matrix (`cmma`), Scaled MMA & Microscaling Types

- **Built-in Microscaling Types (`cubecl-common`):** `e2m1`, `e2m1x2` (`fp4`), `e2m3`, `e3m2` (FP6), `e4m3`, `e5m2` (`fp8`), `ue8m0`, and `QuantScheme` supporting both single-level OCP MX (`per_block([32], ScaleDtype::UE8M0)`) and two-level NVFP4 (`per_block([16], ScaleDtype::UE4M3).per_tensor(ScaleDtype::F32)`).
- **Three Queryable Matrix Core Tiers (`cubecl_core::frontend::cmma`):**
  1. `cmma::Matrix` (`cmma` / `cube_mma`) — Portable cooperative matrix across CUDA WMMA, HIP rocWMMA, Vulkan `VK_KHR_cooperative_matrix`, and Metal `simdgroup_matrix`.
  2. `MmaDefinition::new` (`mma`) — Manual warp-level MMA with `ldmatrix` / `stmatrix` (SM80+ / SM89 / CDNA).
  3. `MmaDefinition::new_scaled` + `execute_scaled` (`scaled_mma`) — Native Blackwell (`sm_120f`) hardware block-scaled MMA (`m16n8`) via `cubecl-cpp` / PTX escape hatch.

---

## 2. Cargo Workspace Layout & Dependency DAG

```text
cria.rs/
├── Cargo.toml                  # Workspace root + compiler-crate dev opt-level=3 overrides
├── recipes/
│   ├── models/
│   │   ├── qwen4-35b-a3b.toml       # Primary target (40L, 3:1 DeltaNet+QSA, 4-branch residual, PLE)
│   │   ├── qwen4-tiny-fixture.toml  # Synthetic 2-layer Qwen4 CI fixture
│   │   └── qwen3-30b-a3b.toml       # Secondary reference MoE recipe
│   ├── quants/
│   │   ├── mxfp4-moe-mxfp8-attn.toml
│   │   └── nvfp4-moe-mxfp8-attn.toml
│   └── hardware/
│       ├── nvidia-sm89-ada.toml
│       ├── nvidia-sm120-blackwell.toml
│       ├── amd-rdna4-vulkan.toml
│       ├── intel-xe2-vulkan.toml
│       └── apple-m-metal.toml
├── crates/
│   ├── cria-recipes/           # Declarative TOML/JSON schema, validation, tensor-name matcher
│   ├── cria-ocp/               # Safetensors & GGUF streaming intake, OCP packer, mmap reader + SHA-256
│   ├── cria-planner/           # Hardware prober (cria probe), asymmetric multi-GPU PP/EP/TP + 3-tier planner
│   ├── cria-kernels/           # Pinned cubecl=0.11.4 + cubek=0.3.1 traits & #[cube] kernels (no runtime feature)
│   ├── cria-runtime/           # (v0.2+) Graph executor, PLE offload, 3-tier expert cache, paged KV + Radix
│   ├── cria-server/            # Axum OpenAI + Anthropic HTTP/SSE API, /slots & /metrics
│   └── cria-cli/               # `cria` binary — owns CubeCL backend Cargo features
├── tests/
│   └── qwen4_fixture_e2e.rs    # Fast-CI 2-layer synthetic Qwen4 E2E pack/verify/GGUF/plan suite
└── docs/
    └── architecture.md
```

### Acyclic Dependency DAG

```mermaid
flowchart TD
    recipes["cria-recipes (zero GPU deps)"]
    ocp["cria-ocp"]
    planner["cria-planner"]
    kernels["cria-kernels (cubecl =0.11.4, no runtime)"]
    runtime["cria-runtime (v0.2+)"]
    server["cria-server"]
    cli["cria-cli (enables backend features)"]

    ocp --> recipes
    planner --> recipes
    planner --> ocp
    kernels --> recipes
    runtime --> recipes
    runtime --> ocp
    runtime --> planner
    runtime --> kernels
    server --> runtime
    cli --> recipes
    cli --> ocp
    cli --> planner
    cli --> kernels
```

---

## 3. `cria-recipes` Declarative TOML Schemas (`schema_version = 1`)

### 3.1 Primary Model Graph Recipe: `recipes/models/qwen4-35b-a3b.toml`

`Qwen4-35B-A3B` exercises every key primitive in `cria.rs` from day one:
- **Hybrid 3:1 backbone:** 30 Gated DeltaNet linear-attention layers + 10 Qwen Sparse Attention (QSA) layers (40 total).
- **4-branch gated residual (HyperConnections):** 4 parallel residual streams with bottleneck rank `256` mixing.
- **256-expert MoE + 1 shared expert:** 8 active routed experts + 1 always-active shared expert per token.
- **Layer-2 PLE / n-gram table (~20.5B params):** Isolated in `shard-ple-00000.ocp` (`tier_hint = "ram_or_nvme"`). With **zero-copy `mmap` PLE offload in v0.2**, core MXFP4/MXFP8 GPU weights (~20–21 GB) fit inside a single 24 GB RTX 4090 without waiting for v0.3.

```toml
schema_version = 1

[meta]
id = "qwen4-35b-a3b"
family = "qwen4_moe"
display_name = "Qwen4-35B-A3B"

[dimensions]
vocab_size = 248320
hidden_size = 2048
num_layers = 40
rms_norm_eps = 1e-6
tie_word_embeddings = false
max_position_embeddings = 1048576

[residual]
kind = "gated_multi_branch"
branches = 4
bottleneck_rank = 256

[layer_pattern]
repeat = ["deltanet_moe", "deltanet_moe", "deltanet_moe", "qsa_moe"]

[linear_attention]
kind = "gated_deltanet"
num_k_heads = 16
num_v_heads = 32
key_head_dim = 128
value_head_dim = 128
conv_kernel = 4
gate_activation = "silu"
state_dtype = "bf16"

[attention]
kind = "qsa"
num_heads = 16
num_kv_heads = 2
head_dim = 256
qk_norm = true
rope_theta = 10000000.0
rope_style = "neox"
indexer_block_size = 4
top_k_blocks = 512

[moe]
num_routed_experts = 256
num_experts_per_tok = 8
moe_intermediate_size = 512
num_shared_experts = 1
shared_intermediate_size = 512
router_activation = "softmax"
norm_topk_prob = true
expert_activation = "swiglu"

[ple]
enabled = true
inject_layer = 2
ngram_orders = [2, 3]
table_entries = 10000000
embed_dim = 2048
table_dtype = "fp8_e4m3"
tier_hint = "ram_or_nvme"

[mtp]
enabled = true
num_draft_heads = 1
prefix = "mtp.{head}"
```

`recipes/models/qwen4-tiny-fixture.toml` mirrors this exact topology at CI scale (2 layers: `deltanet_moe` + `qsa_moe`, 4-branch residual, 8 routed + 1 shared expert, 1024-entry PLE table). `recipes/models/qwen3-30b-a3b.toml` serves as a secondary pure-GQA MoE reference recipe.

### 3.2 OCP Quantization Recipe

Rules are evaluated **top-down, first-match-wins** against canonical tensor names:
- Rule 1: norms, `*gated_residual*`, `*mlp.gate.weight`, `lm_head.weight`, `model.embed_tokens.weight`, `*vision*`, `*conv1d*`, `*A_log*`, `*dt_bias*` → `bf16` (`tier_hint = "vram"`).
- Rule 2: `*ple*`, `*ngram*`, `*engram*` → `fp8_e4m3` + per-tensor `f32` scale (`tier_hint = "ram_or_nvme"`).
- Rule 3: `*.mlp.experts.*` → `mxfp4_e2m1` (`k=32`, `ue8m0`) or `nvfp4_e2m1` (`k=16`, `e4m3` + `f32` tensor scale), `tier_hint = "adaptive_hot"`, `pack_layout = "expert_grouped"`.
- Rule 4: `*.self_attn.*`, `*.linear_attn.*`, `*.shared_expert*`, `mtp.*` → `mxfp8_e4m3` (`k=32`, `ue8m0`), `tier_hint = "vram"`.

### 3.3 Hardware & Multi-GPU Recipe

Each recipe under `recipes/hardware/` captures `[meta]`, `[backend]`, `[compute]`, `[tiles.decode]`, `[tiles.prefill]`, `[memory]`, `[multi_gpu]`, and `[host_tiers]`.

---

## 4. Canonical OCP Microscaling Binary Bundle Layout (`.cria`)

### 4.1 Directory Structure

```text
<model>.cria/
├── cria.manifest.json
└── shards/
    ├── shard-00000.ocp     # Dense, norms, 4-branch residual, attention, shared experts (Tier 1 VRAM)
    ├── shard-00001.ocp     # Routed MoE expert slices (4 KiB-aligned, grouped by L{l}.E{e})
    ├── ...
    └── shard-ple-00000.ocp # PLE / n-gram lookup tables (Tier 2 RAM / Tier 3 NVMe mmap)
```

### 4.2 `.ocp` Shard Header (4096 Bytes / 1 OS Page, Little-Endian)

| Offset | Size | Type | Field | Description |
|--------|------|------|-------|-------------|
| `0x000` | 8 | `[u8; 8]` | `magic` | `b"CRIAOCP\0"` |
| `0x008` | 4 | `u32` | `version` | `1` |
| `0x00C` | 4 | `u32` | `flags` | Bit flags (reserved, `0`) |
| `0x010` | 4 | `u32` | `shard_index` | 0-based index |
| `0x014` | 4 | `u32` | `shard_count` | Total shards in bundle |
| `0x018` | 8 | `u64` | `alignment` | `4096` |
| `0x020` | 8 | `u64` | `tensor_count` | Number of tensor records in this shard |
| `0x028` | 32 | `[u8; 32]` | `payload_sha256` | SHA-256 over bytes `[4096..EOF]` |
| `0x048` | 4024 | `[u8; 4024]` | `reserved` | Zero-padded to byte `4096` |

### 4.3 Split Data + Scale Planes (SoA) & Expert-Grouped Slices

- **Internal plane alignment:** 64 bytes (for 128-bit coalesced GPU loads and SIMD alignment).
- **Tensor / Expert slice alignment:** 4096 bytes (page-aligned for zero-copy `mmap`, Direct I/O, and NVMe async reads).
- **Expert-Grouped Slices:** Packs `(gate_proj, up_proj, down_proj)` data + scale planes for one `(layer, expert)` contiguously into a single 4 KiB-aligned slice (`expert_slice_id = "L{l}.E{e}"`), turning a cold NVMe expert miss into one contiguous async read.

### 4.4 Exact Bit Packing & Effective Bits-Per-Parameter

| Format | Elem Type | Block Size ($k$) | Scale Type | Tensor Scale | Packing Rule | Effective bpp |
|--------|-----------|------------------|------------|--------------|--------------|---------------|
| `MXFP4` | `e2m1x2` | 32 | `ue8m0` (1 B) | none | Low nibble = even elem `2i`, high nibble = odd elem `2i+1` (16 B data + 1 B scale / 32 elems) | **4.25 bpp** |
| `NVFP4` | `e2m1x2` | 16 | `e4m3` (1 B) | `f32` | Same nibble order (8 B data + 1 B scale / 16 elems) + 1 global `f32` scale | **4.50 bpp** |
| `MXFP6` | `e3m2` / `e2m3` | 32 | `ue8m0` (1 B) | none | 32 elems = 24 bytes = `6 × u32` bit-packed + 1 B scale | **6.25 bpp** |
| `MXFP8` | `e4m3` / `e5m2` | 32 | `ue8m0` (1 B) | none | 1 B/elem (32 B data + 1 B scale / 32 elems) | **8.25 bpp** |
| `BF16` / `FP16` | native | — | — | none | Contiguous row-major (2 B/elem) | **16.0 bpp** |
| `FP8` | `e4m3` / `e5m2` | — | — | optional `f32` | Contiguous row-major (1 B/elem) | **8.0 bpp** |

---

## 5. 4-Phase Milestone Plan & Verification Gates

### v0.1 — Hardware Probe, Recipes, Universal OCP Intake/Packer & Static Planner
- **Deliverables:**
  - `cria-recipes` (`qwen4-35b-a3b`, `qwen4-tiny-fixture`, `qwen3-30b-a3b`, quant & hardware recipes).
  - `cria-ocp` (Safetensors + GGUF v2/v3 streaming intake, MXFP4/NVFP4/MXFP6/MXFP8/BF16/FP16/FP8 packer, zero-copy `mmap` reader, SHA-256 verifier).
  - `cria-planner` (`cria probe` CUDA+Vulkan+CPU SIMD+RAM+NVMe detector + static asymmetric multi-GPU & 3-tier memory estimator).
  - `cria-kernels` (pinned `cubecl = "=0.11.4"` + `cubek = "=0.3.1"` internal trait boundary + `QuantScheme` bridge + `#[cube]` smoke kernel).
  - `cria-cli` (`probe`, `pack`, `inspect`, `plan`).
  - `tests/qwen4_fixture_e2e.rs` (2-layer synthetic Qwen4 E2E fixture CI suite).
- **Verification Gates:**
  - 100% unit + E2E tests passing (`MXFP4`/`NVFP4`/`MXFP6`/`MXFP8` round-trip, GGUF `F16`/`Q8_0`/`Q4_0`/`Q4_K` parity, SHA-256 1-bit tamper detection).
  - `Qwen4-35B-A3B` plan on single 24 GB RTX 4090 + 64 GB RAM verifies `fits_core_in_vram == true` with PLE offloaded to Tier-2 RAM/NVMe.
  - Asymmetric simulated multi-GPU tests (`24G + 12G`, `24G + 16G + 8G`) verify proportional layer & hot-expert allocation.
  - `cria probe --json --bench-io` verified on local RTX 4090 host; `vulkan` (`wgpu-spirv`) backend resolves cleanly.

### v0.2 — Fused MXFP4/MXFP8 CubeCL Forward Pass + Qwen4 Core + Zero-Copy PLE Offload
- **Deliverables:**
  - `cria-kernels`: fused register-dequant MXFP4/NVFP4/MXFP8 GEMV & CMMA GEMM, grouped MoE GEMM, RMSNorm, RoPE, SwiGLU, Gated DeltaNet recurrence scan, QSA sparse attention, 4-branch gated residual mixer, `CollectiveTransport` (`CubeClNativeCollective` + `PinnedHostRingCollective`).
  - **Pulled forward from v0.3:** zero-copy `mmap` RAM/NVMe **PLE / n-gram table lookup** so `Qwen4-35B-A3B` core MXFP4/MXFP8 weights (~20–21 GB) run inside a single 24 GB RTX 4090 immediately.
  - `cria-runtime`: single-stream executor with `Client::start_capture` / `Graph::replay`.
  - `cria run` & `cria bench` verified on **CUDA (LLVM → NVPTX)** and **Vulkan (`wgpu-spirv`)**, plus asymmetric multi-GPU PP/EP.
- **Verification Gates:**
  - Synthetic 2-layer `qwen4-tiny-fixture` matches BF16 reference logits within strict tolerance on both CUDA and Vulkan.
  - Full `Qwen4-35B-A3B` logits: **KL-divergence < 0.05** and **≥ 95% top-1 token agreement** vs BF16/Q8_0.
  - Fused MXFP4 GEMV achieves **≥ 85% peak VRAM bandwidth** (≥ 850 GB/s on RTX 4090) with zero unpacked weight buffers in VRAM.
  - Zero-copy PLE lookup adds `< 5%` decode step overhead with `0 B` of PLE table stored in VRAM.

### v0.3 — 3-Tier Adaptive Expert Hierarchy, CPU SIMD Overflow & Multi-Agent KV/Radix Cache
- **Deliverables:**
  - Tier-1 distributed LFU/LRU hot-expert cache across GPUs.
  - Tier-2 pinned system RAM pool + native CPU SIMD (`AVX2` / `AVX-512` / `VNNI` / `NEON`) overflow expert runner.
  - Tier-3 async overlapped NVMe expert streaming.
  - Paged Flash Attention with FP16 / FP8 / INT8 KV cache + Radix-Tree prefix cache across `--slots N`.
- **Verification Gates:**
  - Zero-OOM 3-tier execution under constrained caps (`--vram-budget 8G --ram-budget 12G`) with **> 85% hot-expert hit rate** and **≥ 70% I/O–compute overlap**.
  - Native CPU SIMD MXFP4/MXFP8 matvec achieves **≥ 70% of host DDR5 bandwidth**.
  - 8 concurrent slots sharing a 16K-token prefix achieve **≥ 90% KV block reuse** and **> 5× prefill TTFT reduction** (bit-exact logits).

### v0.4 — Autotuning, MTP Speculative Drafting, Chunked Prefill & OpenAI/Anthropic Server
- **Deliverables:**
  - Persistent CubeCL autotuning (`persistence`).
  - Optional Blackwell `scaled_mma` (`cuda-cpp` / PTX escape hatch). v0.4 only has the hook, `cria_kernels::ScaledMma`. It is unverified without an `sm_120` GPU.
  - MTP speculative drafting & lossless verification.
  - Continuous batching with chunked prefill.
  - `cria-server`: OpenAI (`/v1/chat/completions`) & Anthropic (`/v1/messages`) HTTP/SSE API, tool calling, reasoning-effort controls, `/slots` and `/metrics` live telemetry.
- **Verification Gates:**
  - 32K prefill on Slot 0 induces **< 15% p95 ITL jitter** on decoding Slots 1–7.
  - MTP achieves **≥ 1.6× decode speedup** with lossless acceptance.
  - 16-slot 30-minute soak test passes OpenAI + Anthropic SDK conformance suites with zero VRAM leak (±1% on drain).
- **Results:** [v0.4 benchmarks](v0.4-benchmarks.md).

### v0.5 — More Model Architectures
- **Deliverables:**
  - A registry, `cria_recipes::arch`, with one file per family. A family turns a published configuration into a recipe with a `[decoder]` section, and says what every published tensor is for.
  - `BlockEngine` for devices and `HostBlocks` for the CPU. Both run any list of blocks: attention with local and global positions, latent and vector attention, indexes that pick tokens or groups of them, Mamba-2, Gated DeltaProduct, experts, n-gram lookups, streams with learned weights, and layers that run several times.
  - Published NVFP4, MXFP4 and FP8 codes stay as they are.
- **Verification Gates:**
  - Every tensor in the real shard headers has a place, with the right type, shape and scales.
  - A small model with the same architecture gives the logits of the official code on CUDA **and** Vulkan.
- **Results:** [which models run](models.md).
