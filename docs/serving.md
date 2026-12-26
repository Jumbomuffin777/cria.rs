# Batched steps, slots and memory

Qwen4 and all [models that are lists of blocks](models.md) run in batched steps on a single device. A step takes one token from every decoding request and fills up with prompt tokens of one more. Qwen3 uses the same scheduler and runs token by token. [`cria serve`](server.md) offers all of this over HTTP.

```sh
cria run --bundle qwen4.cria --backend cuda --prompt "What is the capital of France?"
cria run --bundle qwen4.cria --backend cuda --slots 2 --prompt-tokens 1,42,7 --extra-tokens 1,42,9
cria plan --model recipes/models/qwen4-35b-a3b.toml --quant recipes/quants/nvfp4-moe-mxfp8-attn.toml \
  --bundle qwen4.cria --slots 8 --context-len 36864 --kv-tokens 65536
```

## Results do not depend on the load

Every row of a step is computed by the same lanes in the same order, whatever else is in the batch. A request therefore gets the same tokens alone and next to fifteen others, with the prompt split in any way, and with a fixed seed also when it samples. The tests compare raw bits.

Experts that run on the CPU are the exception. The CPU adds in another order, so its results differ in the last bits, and often used experts move to the device while the engine runs. The differences are tiny: all prompts of the [reference comparison](stabilization.md#full-weight-qwen4-parity) still pick the same tokens with half of the experts on the CPU. But where two tokens are almost equally likely, the same question can get another answer the next time.

## Scheduling

- Every decoding request advances in every step. Prompt tokens are added until steps take 8% longer than without them, measured with the steps in between that have none. `--max-slowdown` changes the limit. Without decoding requests a prompt gets the whole step.
- Phases without prompts save up to two seconds of that time. A new prompt runs at full speed until they are used up, so short questions and follow-ups are answered at once. Longer prompts then go on at the limit, which takes a while: next to several decoding requests that is one or two tokens per step.
- Pages of 16 tokens are shared between requests with the same beginning. Recurrent state cannot be rewound, so a prompt resumes where a snapshot was taken: at the last whole page of a prompt, where a conversation goes on, and where a prompt leaves the text that it shares with earlier ones. A conversation's new snapshot replaces its previous one. While there is room, more snapshots are spread over long prompts. `--checkpoint-mib` limits them, and each takes about 70 MiB for Qwen4-35B-A3B.
- A request that starts like one in progress waits for those pages instead of computing them again.
- When pages run out, unused prefixes go first. After that the youngest request returns to the queue and later continues from its tokens. Cancelled requests free their pages at once.

## Memory

All buffers are allocated at start and never grow or move. A plan lists them to the byte, next to weights and experts.

Plans start from the memory that no other program uses. On Windows only the management library knows it: `cuMemGetInfo` reported 23.0 GiB free on a card where other programs left 19.1. NVIDIA recipes keep 1.5 GiB in reserve, because CUDA becomes about five times slower once Windows has to move its memory. `--vram-budget 14G` leaves more for others. It cannot raise the limit.

Windows also backs every byte of VRAM with a byte of its commit limit, which is RAM plus page file. A plan therefore leaves 8 GiB of that to other programs, and says so when it is the tighter limit.

If experts do not fit, the last layers keep at least half of theirs, chosen by recent use. The CPU runs the others from mapped files while the device runs its own. Each such layer costs about half a millisecond per step.

`--kv-format auto` takes the most exact cache that leaves all experts in VRAM. INT8 stores one scale per head and token. It is as small as FP8 and about five times more accurate.

| Format | Bytes per token, Qwen4-35B-A3B | Typical logit error in the test model |
|---|---|---|
| `f32` | 42,240 | exact |
| `fp16` | 21,760 | 0.04% |
| `int8` | 11,680 | 1% |
| `fp8` | 11,680 | 5% |

## Guesses

A decoding request can check guesses of its next tokens in the same step. Every token is still drawn from the model's own distribution, with the same random number as without guesses, and a guess counts only if it is that token. Guesses can make an answer faster, but never change it.

| `--drafter` | Where guesses come from | VRAM |
|---|---|---|
| `mtp` | The draft layer that was trained with the model | 2 to 3% of the model, planned with the rest |
| `ngram` | What followed the last few tokens earlier in the same text | none |
| `<dflash2-dir>` or `--draft <dflash2-dir>` | Companion DFlash-2 parallel block-diffusion drafter (`BF16`, `NVFP4`, or `INT4`) reading watched hidden states and sharing `lm_head` | drafter weights + sliding-window KV (codebooks stay mmap'd on host), reserved by the planner |
| `--draft small.cria` | A small model with the same vocabulary | that model |

`auto` takes the draft layer if the checkpoint has one, and n-grams otherwise. `--drafts` limits the guesses per slot and step (defaulting to `min(block_size - 1, 7)` for DFlash-2, or `5` otherwise). How many are really checked depends on how often they were right and on what a row costs at the moment, so guesses fade out when they do not pay.

## Kernels and recordings

The fastest shape of a kernel depends on the device, the backend and the driver. The first start measures the candidates on the engine's own weights, which takes about half a minute, and checks that each one gives the same result. If other programs disturb the measurement of a kernel, it keeps its built-in shape and the next start measures it again. Later starts read the winners from an SQLite file in the user's cache directory or in `CRIA_CACHE_DIR`. Entries belong to one device, backend, driver and kernel source, so an update measures again. `--tuning off` uses built-in shapes, and `--tuning FILE` another file.

A step consists of more than a thousand kernel launches. The engine records them once for every step size, which are powers of two, and replays the recording afterwards, as a CUDA graph or a Vulkan command list. Layers with experts on the CPU split the recording, because the host has to act in between. If a backend refuses to record, launches run one by one with the same results.

## Measuring

```sh
cria bench-serving --bundle qwen4.cria --text long.txt --backend cuda --decoding 7 --prefill 32768
```

This reports the time between tokens of seven decoding slots, alone and beside a long prompt. `cria bench-drafts` answers typical prompts by turns with and without guesses, on the same engine, and stops if an answer differs.
