# cria.rs

> **v0.4** serves many requests at once and speaks the chat APIs of OpenAI and Anthropic. It adds batched steps, chunked prompts, guesses from the model's own draft layer, tuned kernels and recorded steps. See [the server](docs/server.md), [how it schedules and plans](docs/serving.md), [the measurements](docs/v0.4-benchmarks.md) and [validation and limits](docs/stabilization.md).
>
> **v0.5** adds the text models Muse Glimmer 1.5, Cascade 3, Dory2.0, NemoChonk, Hy4.1 Flash, DeepSeek V4.1 Flash and GLM-5.4, which are described as lists of blocks. Qwen4, Dory2.0 and Muse Glimmer have been checked with real weights. Of the others, small models with random weights match the official code on CUDA and Vulkan. [Which models run, and how sure that is](docs/models.md) has the details.
>
> **Intel Arc** cards work with Vulkan now, one card at a time. [Results and limits](docs/intel-arc.md).
>
> **Macs** with Apple silicon run models on their GPU now, with Metal. [Results and limits](docs/apple-metal.md).

**cria.rs** is a Rust-native universal **OCP Microscaling** (`MXFP4` / `MXFP6` / `MXFP8` / `NVFP4` / `BF16`) intake, asymmetric multi-GPU & 3-tier memory planner, and cross-vendor LLM inference runtime powered by **CubeCL**.

## Measured Benchmarks (`v0.2` – `v0.3`)

Host: NVIDIA GeForce RTX 4090 (SM 8.9, 24 GiB, 1008 GB/s GDDR6X peak, **no CUDA Toolkit / no `nvcc`**) + Intel i9-13900KF (24C/32T, AVX2+FMA) + 64 GiB DDR5.

| Benchmark | Backend | Size | Throughput / Latency | % Peak | Max Error |
|-----------|---------|------|----------------------|--------|-----------|
| `cria bench --op pack` (MXFP4) | CPU (Rayon + branchless FP8) | 16384×4096 BF16-equiv | **9.49 GB/s** | — | — |
| `cpu-simd-mxfp4` (8192×4096) | **CPU (`avx2+fma` + Rayon)** | 17.9 MB | **90.0 GB/s** | — | `0.000009` |
| `cpu-simd-mxfp8` (8192×4096) | **CPU (`avx2+fma` + Rayon)** | 34.7 MB | **71.7 GB/s** | — | `0.000006` |
| `gemv-mxfp4` (32768×16384, 4 rows/warp) | **CUDA (LLVM→NVPTX)** | 285.4 MB (> 72 MB L2) | **826.3 GB/s** | **82.0%** | `0.00003` |
| `gemv-mxfp4` (32768×16384, 4 rows/warp) | Vulkan (`wgpu-spirv`) | 285.4 MB (> 72 MB L2) | **727.3 GB/s** | 72.2% | `0.00003` |
| `gemv-mxfp8` (16384×16384, 2 rows/warp) | **CUDA (LLVM→NVPTX)** | 277.0 MB (> 72 MB L2) | **819.4 GB/s** | **81.3%** | `0.00006` |
| `gemv-mxfp8` (16384×16384, 2 rows/warp) | Vulkan (`wgpu-spirv`) | 277.0 MB (> 72 MB L2) | **794.4 GB/s** | 78.8% | `0.00006` |
| `grouped-moe` (`E=256, k=8, H=2048, I=512`) | **CUDA (LLVM→NVPTX)** | 13.4 MB active (2 dispatches) | **36.1 µs/layer** (`370.2 GB/s`) | 36.7% | `0.000721` |
| `grouped-moe` (`E=256, k=8, H=2048, I=512`) | Vulkan (`wgpu-spirv`) | 13.4 MB active (2 dispatches) | **41.7 µs/layer** (`320.5 GB/s`) | 31.8% | `0.000736` |

### `v0.3` 3-Tier, 8-Slot Radix Prefix & Real Checkpoint Verification

- **Real `Qwen/Qwen3-0.6B` (`1433.62 MiB → 1027.07 MiB` MXFP8+BF16, packed in `4.97s`, SHA-256 verified):**
  - Prompt: `"What is the capital of France? Answer in one short sentence."` (25 tokens, ChatML template)
  - **CUDA:** `"The capital of France is Paris."` (`prefill = 57.2 tok/s`, `decode = 107.33 tok/s`)
  - **Vulkan:** `"The capital of France is Paris."` (`prefill = 38.3 tok/s`, `decode = 50.66 tok/s`)
  - **4 concurrent slots (`--slots 4`, `kv=f32`):** `"The capital of France is Paris."` (`warm_reuse = 61.5%` = full 16/26-token page hit, `prefill_reduction = 1.87x`, `pages_shared = 28`)
- **8-Slot Radix-Tree Prefix Cache (`qwen4-tiny-fixture`: 256 shared + 16 unique tokens, QSA Paged KV + O(1) DeltaNet snapshots + PLE history):**
  - **CUDA & Vulkan:** `reused = 1792`, `computed = 384`, **`warm_reuse = 94.1%`**, **`prefill_reduction = 5.67×`**, **`worst_diff = 0.00000000`** (bit-exact!), `allocated_pages = 0` after drain.
- **3-Tier Constrained Expert Hierarchy (`max_vram=2, max_ram=2` of 8 experts/layer):**
  - **CUDA & Vulkan:** `T1=39`, `T2_cpu=13`, `prefetch=30`, `T3_miss=46`, `promos=38`, `evicts=106`, **`max_KL = 0.000000`**, `max_diff = 0.000028`.
- **`qwen4-tiny-fixture` v0.2 Parity Regression:**
  - **CUDA:** `max_KL = 0.000018` | `top-1 = 10/10 (100.0%)` | `2-stage split max_diff = 0.0000000` | `gpu_ple_bytes = 0`
  - **Vulkan:** `max_KL = 0.000019` | `top-1 = 10/10 (100.0%)` | `2-stage split max_diff = 0.0000000` | `gpu_ple_bytes = 0`

## Workspace Crates

| Crate | Status | Responsibility |
|-------|--------|----------------|
| `cria-recipes` | **v0.5.0** | Declarative TOML/JSON schemas for models (`Qwen4-35B-A3B`, `Qwen3`, and lists of blocks for Muse Glimmer 1.5, Cascade 3, Dory2.0, NemoChonk, Hy4.1 Flash, DeepSeek V4.1 Flash and GLM-5.4), OCP Quantization, and Hardware/Multi-GPU recipes. One file per family turns a published configuration into a recipe |
| `cria-ocp` | **v0.5.0** | Streaming Safetensors & GGUF intake, OCP MX/NVFP4 packer, zero-copy `mmap` reader & SHA-256 verifier |
| `cria-planner` | **v0.5.0** | Hardware probing (`cria probe` with volume-matched I/O bench), asymmetric multi-GPU PP/EP/TP planner |
| `cria-kernels` | **v0.5.0** | Fused MXFP4/MXFP8/BF16 CubeCL GEMV, 2-dispatch MXFP4/NVFP4 grouped MoE, native CPU SIMD (`avx2+fma` / `neon` / optional `avx512`) overflow runner, zero-copy `MmapPleTable`, `PinnedHostRingCollective` |
| `cria-runtime` | **v0.5.0** | `GpuEngine` + `ReferenceEngine` for Qwen, `BlockEngine` + `HostBlocks` for models that are lists of blocks, 3-tier adaptive expert cache + async NVMe prefetcher, Paged KV (`F32Exact`/`Fp16`/`Fp8`/`Int8`), Radix-Tree Prefix Cache, `SlotManager` with chunked prompts and speculative drafters, recorded and tuned batched steps, `tokenizers 1.0` + `minijinja` chat templates |
| `cria-server` | **v0.5.0** | OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) HTTP/SSE API with tool calls, reasoning effort, `/slots` & `/metrics` telemetry |
| `cria-cli` | **v0.5.0** | `cria` CLI (`probe`, `pack`, `inspect`, `plan`, `run`, `serve`, `bench`) — owns backend Cargo feature flags (`vulkan`, `cuda`, `metal`) |

## Quick Start

```bash
# Run unit tests + E2E fixtures (default features)
cargo test --workspace

# Run full dual-backend GPU parity & v0.3 suites (Vulkan SPIR-V + CUDA LLVM->NVPTX)
cargo test -p cria-cli --features vulkan,cuda --test qwen4_v02_parity -- --nocapture
cargo test -p cria-cli --features vulkan,cuda --test qwen4_v03_tiers_and_slots -- --nocapture

# Benchmark native CPU SIMD MXFP4/MXFP8 overflow + RTX 4090 GPU kernels
cargo run --release -p cria-cli --features vulkan,cuda -- bench --op cpu-simd-mxfp4 --m 8192 --k 4096 --iters 20
cargo run --release -p cria-cli --features vulkan,cuda -- bench --op gemv-mxfp4 --backend cuda

# Pack and run a real Hugging Face Safetensors checkpoint (auto-copies tokenizer)
cargo run --release -p cria-cli --features vulkan,cuda -- pack \
  --input /path/to/Qwen3-0.6B \
  --model recipes/models/qwen3-0.6b.toml \
  --quant recipes/quants/mxfp4-moe-mxfp8-attn.toml \
  --output /path/to/qwen3-0.6b.cria
cargo run --release -p cria-cli --features vulkan,cuda -- run \
  --bundle /path/to/qwen3-0.6b.cria \
  --prompt "What is the capital of France? Answer in one short sentence." \
  --max-tokens 32 --backend cuda
```

On a Mac, build with `--features metal` and leave out `--backend`.

Serve a packed model to any client of the OpenAI or Anthropic SDKs:

```bash
cria serve /path/to/qwen4-35b-a3b.cria --backend cuda
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}]}'
```

Use `--slots 2 --extra-tokens 1,42,7` to submit a second independent token sequence. The slot count sets capacity. A single prompt runs once.

## Roadmap

- **v0.1** — Hardware probe, recipes, streaming Safetensors/GGUF → `.ocp` packer, static asymmetric multi-GPU planner, and pinned `cubecl = "=0.11.4"` / `cubek = "=0.3.1"` kernel boundary.
- **v0.2** — Fused MXFP4/MXFP8/BF16 CubeCL kernels, 2-dispatch grouped MoE, Gated DeltaNet + QSA + 4-branch gated residual, zero-copy `mmap` PLE offload, dual CUDA (LLVM→NVPTX) + Vulkan (`wgpu-spirv`) bring-up, and `cria run` / `cria bench`.
- **v0.3** — 3-tier VRAM/RAM/NVMe expert caching with async NVMe prefetch, native AVX2+FMA/NEON/AVX-512 CPU SIMD overflow runner, Paged KV & Radix prefix-cached multi-agent slots, and real HF `tokenizer.json` + Jinja2 chat templates verified on `Qwen/Qwen3-0.6B`.
- **v0.4** — Continuous batching with chunked prompts, persistent kernel tuning, recorded steps on CUDA and Vulkan, lossless speculative decoding (draft layer, n-grams or a small model), and an OpenAI/Anthropic HTTP server with `/slots` and `/metrics`.
- **v0.5** — Models as lists of blocks: a registry with one file per family, `BlockEngine` for GPUs and `HostBlocks` for the CPU. Muse Glimmer 1.5, Cascade 3, Dory2.0, NemoChonk, Hy4.1 Flash, DeepSeek V4.1 Flash and GLM-5.4, compared with their official code.
- **Next release** — Intel Arc with Vulkan, Apple silicon with Metal, `--gpu` for machines with several cards, and the first real weights on the block engine.

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option.
