# v0.4 validation and limits

## Execution plans

Build the CLI with the backend features you need. For example, the following commands assume the release executable is on PATH and the bundle was packed with the indicated recipes.

```sh
cargo build --release -p cria-cli --features vulkan,cuda
cria plan --model recipes/models/qwen3-0.6b.toml \
  --quant recipes/quants/mxfp4-moe-mxfp8-attn.toml \
  --bundle qwen3.cria --context-len 256 --json > plan.json
cria run --bundle qwen3.cria --plan plan.json --backend cuda \
  --prompt "What is the capital of France?" --max-tokens 16
```

Use UTF-8 JSON for the plan. Match the slot capacity, KV format and checkpoint limit between planning and execution. A plan can assign contiguous layers to multiple devices. Check that the ordinals match the selected backend, particularly on mixed-vendor systems. Each pipeline stage gets its own per-layer VRAM cap. Stage transfers use host memory. Tensor and expert parallel plans are unsupported by this loader.

`--slots` sets capacity and defaults to one. Supply one `--extra-tokens` CSV per additional request. For example, `--slots 2 --prompt-tokens 1,42,7 --extra-tokens 1,42,9` runs two prompts. Qwen4 on one device runs in [batched steps](serving.md) that keep all sequence state in VRAM. Other models keep the pages of several slots in host memory.

The planner estimates tensor and cache storage, starting from the memory that is free when it runs. Leave room for driver allocations. Single-slot runs of other models keep their exact cache on the device. The original tiny hybrid fixture uses its legacy reference path. Pipeline plans over several devices run token by token.

## Reproducing checks

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p cria-cli --features vulkan,cuda -- --nocapture
cargo test -p cria-planner native_adapter_reports_memory_without_cuda -- --ignored --nocapture
```

On a Mac, use `--features metal` instead of `vulkan,cuda`.

The tests of [the server](server.md#tests) need no GPU, and CI also runs both official SDKs against it.

The device suite checks MXFP4 and NVFP4 expert execution, paged and contiguous logits, repeated requests, eviction and a two-stage plan. Both stages use one physical client in the automated test. A cross-device check needs two physical GPUs. Compare greedy token IDs from the same prompt and bundle with and without a pipeline plan that assigns layers to both cards.

## Qwen4 checkpoint coverage

The importer checks the full Safetensors index against shard filenames and keys. It splits fused experts into logical projections and consumes scale tensors and integer metadata separately. Decoder names and shapes are checked against the recipe before packing. Vision tensors are retained as auxiliary weights. Generation runs the text decoder, and the MTP layer drafts for it. The independent CPU reference supports the legacy fixture only for hybrid models.

Validate each local [BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) or [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e) directory by setting `CRIA_QWEN4` to the directory containing the index and shards.

```sh
cargo test -p cria-ocp --test streaming official_index -- --ignored --nocapture
cargo test --release -p cria-ocp --test streaming pack_full_ple -- --ignored --nocapture
```

The first test checks structural compatibility. The next section compares full-weight results. The second test isolates 128 generated BF16 shards of 1,250,028 rows by 128 columns each, packs them to FP8 and checks the resulting data. Allow 65 GB of temporary disk space. Measure the streaming test process peak RSS separately from compilation.

## Full-weight Qwen4 parity

`tools/qwen4_reference.py` runs the Transformers `Qwen4MoeForCausalLM` forward pass in float32 and streams one layer of weights at a time. It needs Transformers 5.27 or later and a GPU with about 6 GB of free memory, or patience on a CPU. Two references answer different questions. Weights read from the packed bundle isolate runtime errors. Weights read from the original checkpoint also include quantization loss.

```sh
python tools/qwen4_prompts.py --model $CRIA_QWEN4 --long-text docs/architecture.md --out parity
python tools/qwen4_reference.py --config $CRIA_QWEN4 --weights cria:qwen4.cria \
  --prompts parity/prompts.json --out parity/bundle.safetensors
python tools/qwen4_reference.py --config $CRIA_QWEN4 --weights hf:$CRIA_QWEN4 \
  --prompts parity/prompts.json --out parity/original.safetensors

export CRIA_QWEN4_BUNDLE=qwen4.cria CRIA_QWEN4_BACKEND=cuda
export CRIA_QWEN4_REF="parity/bundle.safetensors;parity/original.safetensors"
cargo test --release -p cria-cli --features vulkan,cuda --test qwen4_real_parity -- --ignored --nocapture

export CRIA_QWEN4_CHAT=parity/chat_cases.json
cargo test -p cria-runtime token_ids_match -- --ignored --nocapture
```

`batched_steps_match_reference` runs all prompts side by side in the same batched steps, in chunks of changing size. A reference made with `--mtp` also covers the draft layer. `CRIA_QWEN4_BUDGET=14` limits the VRAM to 14 GiB, so that a part of the experts runs on the CPU.

The prompts cover chat turns, repeated EOS tokens that restart the n-gram history, mixed scripts, and 2,300 tokens that cross the point where sparse attention starts to drop groups. The test compares logits, the top token and the output of every mixer, expert block and layer. With `CRIA_QWEN4_GENERATE` it also writes greedy continuations as a new prompt file. Run the reference on that file to check each generated token.

`--override PATTERN=KIND:DIR` takes matching tensors from another source. It attributes quantization loss to one component, for example `--weights hf:$CRIA_QWEN4 --override "experts=cria:qwen4.cria"`.

## Limits

- Batched steps need one device, and Qwen4 or one of the [models that are lists of blocks](models.md). Qwen3 and pipeline plans run token by token behind the same scheduler and server.
- Experts that run on the CPU round differently, so answers can differ between runs where two tokens are almost equally likely. [Results do not depend on the load](serving.md#results-do-not-depend-on-the-load) has the details.
- Vulkan last ran real weights on a [Radeon](v0.4-benchmarks.md#vulkan-on-a-radeon). On an RTX 4090, that has not been repeated since plans respect the VRAM that is free.
- Vulkan needs subgroups of at least eight lanes. NVIDIA, AMD and [Intel Arc](intel-arc.md) have them, and so do software drivers. [Metal](apple-metal.md) needs Apple silicon, which has 32. `cria` refuses other devices, because the kernels would add up wrong rows there.
- Vulkan drivers have no subnormal numbers, so the seven smallest FP8 numbers are read as zero. In real Qwen4 weights, that is 1.6e-6 of a matrix's norm.
- A drafter that is a second model was only tested with small synthetic models.
- `ScaledMma` is a hook for Blackwell's block-scaled matrix units. It is unverified, and nothing implements it.
- The server does not enforce output formats, returns no probabilities, and takes no images.
