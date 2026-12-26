# Intel Arc

`cria` runs on one Arc card at a time, with Vulkan. This was checked on an Arc Pro B70, a B65 and a B60, on Ubuntu 26.04 with the driver of Mesa 26.2.4, on 2026-12-25.

```bash
cria probe                                               # shows the number of every GPU
cria serve qwen4-35b-a3b.cria --backend vulkan --gpu 1
```

Without `--gpu`, `cria` takes the first discrete GPU. The plan and the engine always use the same one.

## Rows of a cube

Kernels give every row of a cube a job of its own, and add up a row with one subgroup operation. So a row has to fit into a subgroup. Intel's driver compiles each kernel for 16 or 32 lanes, as it likes. A row is now as wide as the smallest subgroup of the device, up to 32:

| Device | Lanes per subgroup | Units per row |
|---|---|---|
| NVIDIA | 32 | 32 |
| AMD with RADV | 64 for these kernels | 32 |
| Intel Arc with ANV | 16 or 32 | 16 |
| Software drivers | 8 | 8 |

Where a subgroup holds several rows, each of them leaves out the values of the others. No kernel needs another barrier for that, and the width is known when a kernel is generated. NVIDIA and AMD get the same code as before. That was compared for the 367 kernels that the small tests generate on an RTX 4090, and for 366 on a Radeon 8060S. Only the two for experts differ, because their code table is now built before any row can leave. (On the RTX 4090, the tuner also tried two shapes that it had not tried before.)

Before this change, 13 of 25 tests of the block engine failed on Arc, and `cria` refused the cards.

## Small models

All tests with small models pass on each of the three cards, and all cards give the same numbers. They cover the seven families of the block engine and Qwen4: every step shape, two slots, shared prefixes, guesses, experts on the CPU, and the official code. [The table of models](models.md#status) has the differences.

## Real weights

| Model | Tokens compared | Same top token | Largest difference | Mean KL divergence |
|---|---|---|---|---|
| Qwen4 35B, NVFP4 | 213, and 207 of the draft layer | all | | 8.8e-8 to 3.3e-7 per prompt |
| Dory2.0 4B, 2 passes | 158 | all | 2.1e-5 | 4.7e-8 |
| Dory2.0 4B, 4 passes | 158 | all | 2.2e-5 | 5.6e-8 |
| Dory2.0 4B, 2,300 tokens | the last 128 | all | 4.7e-5 | 1.4e-7 |
| Muse Glimmer 30B | 379 | all | 2.3e-5 | 3.4e-8 |
| Muse Glimmer 30B, 2,300 tokens | the last 128 | all | 5.5e-4 | 6.9e-8 |

Qwen4 needs 21 GB, so it ran on the B70 and the B65. The other two ran on all three cards, with the same results. [How they were compared](models.md#real-weights).

## Speed

One request, 128 tokens after a prompt of 2,000, without guesses (`--drafter off`). Qwen4 answered five typical prompts instead, first without and then with guesses from its draft layer.

| | Arc Pro B70 | Arc Pro B65 | Arc Pro B60 | Radeon 8060S | RTX 4090, CUDA |
|---|---|---|---|---|---|
| Memory bandwidth | 608 GB/s | 608 GB/s | 456 GB/s | 256 GB/s | 1008 GB/s |
| Dory2.0, 2 passes: answer | 39.5 tok/s | 35.6 tok/s | 23.5 tok/s | 14.2 tok/s | 68.3 tok/s |
| Dory2.0, 2 passes: prompt | 272 tok/s | 186 tok/s | 170 tok/s | 126 tok/s | 762 tok/s |
| Muse Glimmer: answer | 23.6 tok/s (29.0 short) | 15.5 tok/s | 10.0 tok/s | 9.4 tok/s (11.6 short) | 39.2–41.7 tok/s |
| Muse Glimmer: with DFlash-2 | 29.9 tok/s (`--drafts 3`) | | | 21.2 tok/s (`--drafts 7`) | 85.2 tok/s (`--drafts 7`) |
| Muse Glimmer: prompt | 66 tok/s | 41 tok/s | 40 tok/s | 65 tok/s | 234 tok/s |
| Qwen4: answer | 65.6 tok/s | 45.8 tok/s | | 27.0 tok/s | 134.9 tok/s |
| Qwen4: with guesses | 113.1 tok/s | 78.7 tok/s | | 52.6 tok/s | 260.0 tok/s |

For each token of an answer, Dory2.0 reads 10.3 GB of BF16 weights and Muse Glimmer 14.9 GB of four-bit ones. With the coalesced 8-code/lane register-dequant four-bit kernel on 32-lane devices and the 16-code/lane shared-table kernel on Arc, Muse Glimmer reaches ~60% of bandwidth on an RTX 4090 (short context) and up to 71% on an Arc Pro B70; adding its DFlash-2 drafter pushes effective decode throughput to 85.2 tok/s on RTX 4090 (`2.18×`, up to 114.6 tok/s on `math`) and 21.2 tok/s on Radeon 8060S (`1.86×`, up to 28.6 tok/s on `edit`). On Arc without XMX matrix kernels yet, multi-row verification scales less steeply so `--drafts 3` yields the best net speedup (up to 33.9 tok/s).

By default, `cria` also guesses tokens from text that repeats. With the prompt of this test, that makes Dory2.0 1.3 times as fast on the B70.

## Limits

- Kernels for matrix units (XMX) do not exist yet. They could read prompts much faster.
- Four-bit products have a kernel of their own for rows of 16. With it, Muse Glimmer answers 43% faster on the B70 and 67% faster on the B65, but reads prompts 9 to 17% slower. Both speeds need the same kernel, because an answer must not depend on how its prompt was split into steps.
- The B60 has as many cores as the B65, but gains only 4% from that kernel. It stays at about 150 GB/s there, although it reads BF16 weights at 240 GB/s. The reason is not known.
- Sharing a model between several Arc cards was not tried, and neither was Windows.
