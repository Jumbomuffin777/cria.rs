# Which models run, and how sure that is

A model can be described correctly and still fail on a device. So this page keeps apart what was checked with real weights, what was checked with small stand-ins, and what has not run yet.

| Level | What it takes |
|---|---|
| **Real weights** | The published weights were loaded and compared with a trusted reference on CUDA and Vulkan. |
| **Pretested** | Every tensor in the real shard headers has a place, with the right type, shape and scales. A small model with the same architecture gives the logits of the official code on CUDA **and** Vulkan. |

## Status

| Model | Level | Headers | Small model against the official code | Differences on CUDA, a Radeon and Arc |
|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` | **Real weights** | 64,361 tensors | see [the baseline](qwen4-baseline.md) and [the measurements](v0.4-benchmarks.md) | [CUDA](qwen4-baseline.md), [Radeon](v0.4-benchmarks.md#vulkan-on-a-radeon) and [Arc](intel-arc.md#real-weights) |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | **[Real weights](#real-weights)** | 2,778 tensors | 50 of 50 top tokens | 2.4e-6, 2.5e-6 and 3.0e-6 |
| `meta-models/Muse-Glimmer-1.5-30B-INT4` | Pretested | 2,772 tensors | 14 of 14 top tokens | 2.1e-6, 1.7e-6 and 2.3e-6 |
| `meta-models/Muse-Glimmer-1.5-30B-{BF16,NVFP4,INT4}-assistant` | **[Real weights](#dflash-2-drafters)** | DFlash-2 | matches `z-lab/dflash` (`1.5e-6`–`3.1e-6`) | 9.0e-7–1.4e-6 (CUDA, Radeon, Arc) |
| `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` | Pretested | 6,243 tensors | 50 of 50 top tokens | 8.2e-7, 7.5e-7 and 8.0e-7 |
| `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` | **[Real weights](#real-weights)** | 774 tensors | 50 of 50 top tokens, with 1, 2 and 3 passes and with shared keys | 9.6e-7, 9.3e-7 and 9.5e-7 |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Pretested | 60,861 tensors | 50 of 50 top tokens, and 48 of 48 from the draft layers | 1.2e-6, 1.5e-6 and 1.5e-6 |
| `mistralai/NemoChonk-Flash-422B-A24B-Preview` | Pretested | 77,432 tensors | the same, with the settings in which it differs from Nano | 9.4e-7, 1.0e-6 and 9.3e-7 |
| `tencent/Hy4.1-flash` | Pretested | 1,968 tensors | 50 of 50 top tokens | 7.5e-6, 5.7e-6 and 5.1e-6 |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` | Pretested | 96,085 tensors | 24 of 24 top tokens | 4.2e-7, 5.1e-7 and 4.4e-7 |
| `zai-org/GLM-5.4` | Pretested | 118,980 tensors | 50 of 50 top tokens, with three runs of the loop | 5.2e-6, 5.4e-6 and 6.1e-6 |

The numbers are the largest difference between two logits, relative to the largest logit: on CUDA with an RTX 4090, and on Vulkan with a Radeon 8060S and with [an Arc Pro B70, B65 or B60](intel-arc.md), which all give the same. The same tests compare each device with the engine for the CPU: layer by layer, with steps of every shape, two slots, shared prefixes, guesses, and weights that were packed to 4 and 8 bits.

On an RTX 4090, Vulkan has only run the tests of Muse Glimmer.

CI has no GPU. But it runs the same tests on a software Vulkan driver with eight lanes, against the engine for the CPU. Real drivers round and schedule differently, so run them again on GPUs after a change to kernels or to the engine. They are in `tests/blocks_v05_parity.rs`:

```bash
pip install -r tools/requirements-reference.txt
python tools/tiny_reference.py /tmp/tiny
# The official code of the last two models is not in a release of Transformers yet.
pip install -r tools/requirements-hy4.txt
python tools/tiny_reference.py /tmp/tiny hy_v4_flash
pip install --force-reinstall --no-deps -r tools/requirements-glm5.txt
python tools/tiny_reference.py /tmp/tiny glm_loop
CRIA_TINY=/tmp/tiny cargo test -p cria-cli --features vulkan,cuda --test blocks_v05_parity -- --include-ignored --nocapture
```

Every CI run also keeps `/tmp/tiny` as the artifact `tiny-reference`, so the official code does not have to be installed. Add `cuda::`, `vulkan::` or the name of a family to run less.

Qwen4 keeps its own engine. It shares the checkpoint reader, the packer and the checks of a step with the new code, and its tests with small models pass on CUDA and Vulkan since then.

## Real weights

`tools/real_reference.py` runs the official code with the published weights on a CPU, in float32, and writes down its logits. `tests/blocks_real_parity.rs` compares them with those of a device. One text is a chat with a question and its answer. The other one has 2,300 tokens, which is more than the window of Muse Glimmer.

| Model | Tokens compared | RTX 4090, CUDA | Radeon 8060S | Arc Pro B70, B65, B60 |
|---|---|---|---|---|
| Dory2.0, 2 passes | 158 | 158 top tokens, 2.1e-5 | 158 top tokens, 2.1e-5 | 158 top tokens, 2.1e-5 |
| Dory2.0, 4 passes | 158 | 158 top tokens, 2.2e-5 | 158 top tokens, 2.1e-5 | 158 top tokens, 2.2e-5 |
| Dory2.0, long text | the last 128 | 128 top tokens, 4.6e-5 | 128 top tokens, 4.7e-5 | 128 top tokens, 4.7e-5 |
| Muse Glimmer | 379 | 379 top tokens, 1.8e-5 | 379 top tokens, 2.1e-5 | 379 top tokens, 2.3e-5 |
| Muse Glimmer, long text | the last 128 | 128 top tokens, 5.7e-4 | 128 top tokens, 5.6e-4 | 128 top tokens, 5.9e-4 |

The mean KL divergence is 3e-8 to 1.4e-7 in all of them. Behind its window, Muse Glimmer amplifies round-off: two runs of the official code that only round the rotary angles differently are 7.2e-4 apart. With 2 passes, the official code of Dory2.0 also picks every one of the 120 tokens that the devices answered.

The server was checked with both models on Arc: thinking stays apart from the answer, and four requests at once get the same answers as alone. Dory2.0 also calls tools. [Speeds](intel-arc.md#speed).

```bash
python tools/real_reference.py Dory2.0-4B-BF16 out --prompt "Why is the sky blue?" --answer "$ANSWER" --passes 2 4
CRIA_MODEL=Dory2.0-4B-BF16 CRIA_MODEL_REF=out cargo test --release -p cria-cli --features vulkan,cuda --test blocks_real_parity -- --ignored --nocapture
```

These runs found three mistakes that small models had not shown, and all are fixed: `cria run` stopped with a division by zero for a single request, CubeCL moved all weights around before it recorded a step, and markers of Muse Glimmer's thinking were not recognized.

## DFlash-2 drafters

Muse Glimmer 1.5's companion DFlash-2 drafter heads (`-assistant`, `-NVFP4-assistant`, and `-INT4-assistant`) run on top of `BlockEngine::watch(layers)` and verify guesses losslessly against the target model (both greedy `T=0` and sampled `T>0`, single-slot and multi-slot, and over `cria serve` HTTP streaming).

```bash
cria serve Muse-Glimmer-1.5-30B-NVFP4 --drafter Muse-Glimmer-1.5-30B-NVFP4-assistant
cria bench-drafts --bundle Muse-Glimmer-1.5-30B-NVFP4 --drafter Muse-Glimmer-1.5-30B-NVFP4-assistant --backend cuda
```

By default, DFlash-2 proposes up to `min(block_size - 1, 7)` tokens per step (`--drafts` overrides it, e.g. `--drafts 15` or `--drafts 3`).

Real-weight `cria bench-drafts` results on `Muse-Glimmer-1.5-30B-NVFP4` (5 prompts, 635 generated tokens, **0 mismatches** vs. undrafted target):

| Device & Backend | Drafter | `--drafts` | Temp | Raw tok/s | Drafted tok/s | Speedup | Peak prompt |
|---|---|---|---|---|---|---|---|
| RTX 4090 (CUDA) | `NVFP4-assistant` | 7 (default) | 0.0 | 39.2 | **85.2** | **2.18×** | `math`: **114.6 tok/s** (2.87×, 4.10 tok/step) |
| RTX 4090 (CUDA) | `INT4-assistant` | 7 (default) | 0.0 | 37.3 | **82.6** | **2.21×** | `edit`: **107.5 tok/s** (2.86×, 4.54 tok/step) |
| RTX 4090 (CUDA) | `NVFP4-assistant` | 15 | 0.0 | 35.9 | 52.1 | 1.45× | `edit`: 86.3 tok/s (2.22×, 6.05 tok/step) |
| Radeon 8060S (RADV) | `NVFP4-assistant` | 7 (default) | 0.0 | 11.4 | **21.2** | **1.86×** | `edit`: **27.9 tok/s** (2.48×, 4.38 tok/step) |
| Radeon 8060S (RADV) | `INT4-assistant` | 7 (default) | 0.0 | 11.4 | **21.2** | **1.86×** | `edit`: **28.6 tok/s** (2.55×, 4.54 tok/step) |
| Radeon 8060S (RADV) | `NVFP4-assistant` | 7 (default) | 0.7 | 10.9 | **20.0** | **1.84×** | `edit`: **25.0 tok/s** (2.32×, 4.38 tok/step) |
| Arc Pro B70 (ANV) | `NVFP4-assistant` | 3 | 0.0 | 28.7 | **29.7** | 1.03× | `edit`: **33.9 tok/s** (1.20×, 2.76 tok/step) |
| Arc Pro B70 (ANV) | `INT4-assistant` | 3 | 0.0 | 28.7 | **29.9** | 1.04× | `math`: **33.9 tok/s** (1.18×, 2.70 tok/step) |
| Arc Pro B70 (ANV) | `NVFP4-assistant` | 3 | 0.7 | 27.9 | **28.7** | 1.03× | `edit`: **32.6 tok/s** (1.18×, 2.76 tok/step) |

Tiny-model parity against pinned `z-lab/dflash` (`1a3834c3`) runs in CI via `tools/tiny_dflash2.py` and `crates/cria-runtime/tests/dflash2.rs` across BF16, NVFP4, INT4, and an aligned acceptance-length fixture (`mean_acc = 2.83`, exact match).

## What the comparison covers

`tools/tiny_reference.py` writes checkpoints with random weights in the published layout, and the logits of the official code for them. CI runs it on every push.

| Model | Official code in CI | Written for the comparison |
|---|---|---|
| Muse Glimmer 1.5 | Transformers 5.27.1 | nothing |
| Cascade 3 | Transformers 5.27.1 | nothing |
| Dory2.0 | the vendor's vLLM model file and configuration, and the recurrence from their kernel test | attention, norms, the convolution |
| NemoChonk | nine files of the vendor's vLLM fork: configuration, names, residual streams, routing, attention with its index, draft layers | the arithmetic of the GPU kernels: Gated DeltaProduct, attention, the search of the index, the experts |
| Hy4.1 Flash | Transformers, pull request 50903 | nothing |
| DeepSeek V4.1 Flash | `model.py` and `engram.py` from the published inference code | its GPU kernels: rounding to FP8 and FP4, attention to picked vectors, balanced streams |
| GLM-5.4 | Transformers, pull request 52355 | nothing. It opens a copy with plain values, because Transformers only reads these FP8 weights on a GPU |

vLLM needs a GPU. So its layers are replaced with plain PyTorch in `tools/vllm_on_cpu.py`, and the vendor's files run on top of them. All files and pull requests are pinned by commit, and single files also by SHA-256.

Two things are open in the official code, so the comparison settles them:

- **Equal scores in an index:** the first token wins. That is an option of Hy4.1's code. For GLM-5.4, the reference replaces the sorting function.
- **Rounding on the edge:** DeepSeek V4.1 rounds activations to 8 and 4 bits, so a tiny difference can tip a value. Its own code then gives other logits for a whole prompt than token by token. The reference uses random weights for which that does not happen. The comparison of devices with the CPU does the same, and a test shows that changes of the size of round-off do not matter there.

## Limits

- Text only. Vision and audio weights are left out while loading.
- All weights have to fit into the memory of one device, except for token embeddings and the tables of lookups. Only Qwen4 can keep experts in host memory. So Hy4.1, DeepSeek V4.1, GLM-5.4 and both NemoChonk models are too large for a GPU with 24 GB.
- Drafters for Hy4.1 and DeepSeek V4.1, and the draft layer of GLM-5.4, are not wired up yet. Muse Glimmer 1.5's DFlash-2 drafters (`BF16`, `NVFP4`, `INT4`) and guesses from the prompt work.
- The families that are only pretested may still show problems with real weights that a small model cannot, such as sizes beyond a buffer limit or experts with nearly equal scores.

| Model | Weights for text, as published |
|---|---|
| Muse Glimmer 1.5 30B NVFP4 | 14.6 GiB |
| Cascade 3 30B A3B | 58.8 GiB, or 18.2 GiB with `nvfp4-moe-mxfp8-attn` |
| Dory2.0 4B | 7.7 GiB |
| NemoChonk Nano 95B A7B | 54.5 GiB, which is more than one GPU for desktops has |
| NemoChonk Flash 422B A24B | 237.4 GiB |
| Hy4.1 Flash | 407.8 GiB, of which 118.0 GiB are tables that stay in RAM or on the disk |
| DeepSeek V4.1 Flash | 466.9 GiB, of which 188.8 GiB are such tables |
| GLM-5.4 | 715.8 GiB |

## How to use one

If all weights have formats that the engine reads, a checkpoint opens as it is:

```bash
cria pack --input Muse-Glimmer-1.5-30B-NVFP4 --dry-run     # check every tensor, read no weights
cria serve Muse-Glimmer-1.5-30B-NVFP4
```

Others are packed first. Without `--quant`, weights keep their published format:

```bash
cria pack --input Nemotron-Labs-Cascade-3-30B-A3B --quant recipes/quants/nvfp4-moe-mxfp8-attn.toml --output cascade.cria
```

NemoChonk comes with a `params.json` instead of a `config.json`. Nano has to be packed, because its FP8 weights are published as full values with scales. Its draft layers guess tokens by default.

Hy4.1 and DeepSeek V4.1 have to be packed as well. The first one has a table of integers, and in the second one 32 rows share the scales of their FP8 codes. DeepSeek also needs its `tokenizer.json` for that, because words with several spellings count as one in its lookups. GLM-5.4 opens as it is.

Dory2.0 runs its middle layers one to four times. More passes take longer and answer better, and NVIDIA suggests to start with two. `--share-loop-keys` keeps the keys of the last pass only. That saves memory, but answers can then depend on how a prompt was split, so no tokens are guessed in this mode.

```bash
cria serve NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --passes 2
```

## Chat

| Model | Prompts as in Transformers | Thinking apart from the answer | Tool calls |
|---|---|---|---|
| Qwen4 | its own encoder, compared token by token | yes | yes |
| Qwen3, Cascade 3, Dory2.0 | 20 of 20 each | yes | yes |
| Muse Glimmer 1.5, Hy4.1 Flash, DeepSeek V4.1 Flash, GLM-5.4 | 20 of 20 each | yes | not yet |
| NemoChonk | no, its `tekken.json` is not supported yet | | |

- `tools/chat_reference.py` renders the published templates with Transformers in CI, and cria.rs has to give the same text. The chats have system messages, thinking, tools, calls and results, each with four efforts.
- An effort becomes the closest one that a template knows. Qwen3, Cascade 3 and Dory2.0 can only turn thinking on or off, and GLM-5.4 always thinks.
- Tools are refused for models whose calls have a format that cria.rs cannot read, instead of passing calls on as text.
- The reading of answers was tested with real ones of Qwen4, Dory2.0 and Muse Glimmer. For the other models it was only tested with made-up ones.
- Markers such as `<|eot|>` inside a message stay text for Qwen4. With a template they become control tokens, as in Transformers.
- Templates do not get the date of today. So prompts can be reused the next day, and Muse Glimmer leaves the line with the date out.

## Adding a family

1. A file in `crates/cria-recipes/src/arch` turns the published configuration into a recipe with a `[decoder]` section, and says what every published tensor is for. Settings that it does not know are errors, not warnings.
2. `tools/headers.py` writes the fixture for `crates/cria-ocp/tests/headers.rs` from the headers of the shards.
3. New kinds of blocks go into `decoder.rs`, `HostBlocks`, `BlockEngine` and the planner. The host version comes first, because everything else is measured against it.
4. A writer in `tests/common` and a function for `tools/tiny_reference.py` make small checkpoints in the published layout.
