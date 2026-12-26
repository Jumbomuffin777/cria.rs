"""Tiny Muse Glimmer + DFlash-2 reference checkpoints (BF16, NVFP4, INT4 fractional_q4)
against the pinned official `z-lab/dflash` implementation.

Generates under `folder`:
  - `target_nvfp4/`: tiny Muse Glimmer 1.5 NVFP4 target (`hidden=256`, `layers=4`, `vocab=96`)
  - `target_int4/`:  tiny Muse Glimmer 1.5 INT4 (`fractional_q4`) target + `reference.st`
  - `drafter_bf16/`:  tiny DFlash2DraftModel (BF16) + `reference.st` (forward, propose, dflash_generate)
  - `drafter_nvfp4/`: tiny DFlash2DraftModel (W4A16_NVFP4) + `reference.st`
  - `drafter_int4/`:  tiny DFlash2DraftModel (fractional_q4) + `reference.st`
  - `drafter_aligned/`: tiny DFlash2DraftModel (BF16) whose selector aligns with target greedy steps
    so official `dflash_generate` exercises multi-token acceptance (`mean acceptance >= 3.0`)
"""

import json

import torch
from safetensors.torch import save_file

from tiny_checkpoint import Checkpoint, save

LAYERS = 4
HIDDEN = 256
INTER = 256
VOCAB = 96
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 64
THETA = 500000.0
TARGET_LAYER_IDS = [0, 2]
BLOCK_SIZE = 8
MASK_TOKEN_ID = 95
CONV_KERNEL = 2
CONV_GROUP = 16
SELECTOR_RANK = 32
SELECTOR_TOP_K = 8
DRAFT_LAYERS = 2
DRAFT_WINDOW = 10


def _target_config():
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "intermediate_size": INTER,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": False,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 2.0,
            "final_logit_softcapping": 20.0,
            "sliding_window": 12,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "layer_rope_theta": [THETA] * 3 + [0],
            "rope_parameters": {"rope_type": "default", "rope_theta": THETA},
            "hidden_activation": "silu",
            "attention_bias": False,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
    }


def _build_target(folder, fmt, seed):
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    cfg = _target_config()
    vision = {"num_hidden_layers": 1, "hidden_size": 32, "num_attention_heads": 2}
    vision |= {"intermediate_size": 32, "patch_size": 2}
    c = Checkpoint(seed)
    text = "model.language_model"

    def mat(name, shape, scale):
        if fmt == "nvfp4":
            c.nvfp4(name, shape, scale)
        else:
            c.fractional_q4(name, shape, scale)

    mat(f"{text}.embed_tokens", (VOCAB, HIDDEN), 0.02)
    mat("lm_head", (VOCAB, HIDDEN), 0.02)
    for i in range(LAYERS):
        layer = f"{text}.layers.{i}"
        for name, size in [("q", HEADS * HEAD_DIM), ("k", KV_HEADS * HEAD_DIM), ("v", KV_HEADS * HEAD_DIM), ("gate", HEADS * HEAD_DIM)]:
            mat(f"{layer}.self_attn.{name}_proj", (size, HIDDEN), 0.015)
        mat(f"{layer}.self_attn.o_proj", (HIDDEN, HEADS * HEAD_DIM), 0.015)
        for name in ["gate", "up"]:
            mat(f"{layer}.mlp.{name}_proj", (INTER, HIDDEN), 0.015)
        mat(f"{layer}.mlp.down_proj", (HIDDEN, INTER), 0.015)
        for name in ["input", "post_attention", "pre_feedforward", "post_feedforward"]:
            c.bf16(f"{layer}.{name}_layernorm.weight", (HIDDEN,))
    c.bf16(f"{text}.norm.weight", (HIDDEN,), center=1.0)

    model = MuseGlimmerForConditionalGeneration._from_config(
        MuseGlimmerConfig(**cfg, vision_config=vision), attn_implementation="eager"
    )
    c.load_into(model, unused=["model.vision_"])
    save(folder, cfg, c)
    return model, cfg


def _drafter_config(fmt):
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_hidden_layers": DRAFT_LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": THETA, "rope_type": "default"},
        "vocab_size": VOCAB,
        "max_position_embeddings": 4096,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "is_causal": False,
        "num_target_layers": LAYERS,
        "sliding_window": DRAFT_WINDOW,
        "use_sliding_window": True,
        "max_window_layers": DRAFT_LAYERS,
        "layer_types": ["sliding_attention"] * DRAFT_LAYERS,
        "dflash_config": {
            "block_size": BLOCK_SIZE,
            "mask_token_id": MASK_TOKEN_ID,
            "target_layer_ids": TARGET_LAYER_IDS,
            "conv_kernel_size": CONV_KERNEL,
            "conv_group_size": CONV_GROUP,
            "selector_rank": SELECTOR_RANK,
            "selector_top_k": SELECTOR_TOP_K,
        },
    }
    if fmt == "nvfp4":
        cfg["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
        }
    elif fmt == "int4":
        cfg["quantization_config"] = {
            "quant_method": "fractional_q4",
            "bits": 4,
            "group_size": 256,
        }
    return cfg


def _build_drafter(folder, fmt, seed, target_model, prompt_ids, greedy_trajectory=None):
    from dflash.model import (
        DFlash2DraftModel,
        _make_cache,
        _output_head,
        _raw_input_embeddings,
        dflash_generate,
        extract_context_feature,
    )
    from transformers import Qwen3Config

    cfg = _drafter_config(fmt)
    c = Checkpoint(seed)

    def mat(name, shape):
        if fmt == "bf16":
            c.bf16(f"{name}.weight", shape, spread=0.08)
        elif fmt == "nvfp4":
            c.nvfp4(name, shape, 0.015, ())
        else:
            c.fractional_q4(name, shape, 0.012)

    mat("fc", (HIDDEN, len(TARGET_LAYER_IDS) * HIDDEN))
    c.bf16("hidden_norm.weight", (HIDDEN,), center=1.0, spread=0.1)
    c.bf16("norm.weight", (HIDDEN,), center=1.0, spread=0.1)

    groups = HIDDEN // CONV_GROUP
    for l in range(DRAFT_LAYERS):
        p = f"layers.{l}"
        c.bf16(f"{p}.input_layernorm.weight", (HIDDEN,), center=1.0, spread=0.1)
        c.bf16(f"{p}.post_attention_layernorm.weight", (HIDDEN,), center=1.0, spread=0.1)
        c.bf16(f"{p}.attention_conv.base_kernel", (2, CONV_KERNEL, HIDDEN), center=0.5, spread=0.1)
        c.bf16(
            f"{p}.attention_conv.kernel_projection.weight",
            (2 * CONV_KERNEL * groups, HIDDEN),
            spread=0.05,
        )
        c.bf16(f"{p}.mlp_conv.base_kernel", (2, CONV_KERNEL, HIDDEN), center=0.5, spread=0.1)
        c.bf16(
            f"{p}.mlp_conv.kernel_projection.weight",
            (2 * CONV_KERNEL * groups, HIDDEN),
            spread=0.05,
        )
        mat(f"{p}.self_attn.q_proj", (HEADS * HEAD_DIM, HIDDEN))
        mat(f"{p}.self_attn.k_proj", (KV_HEADS * HEAD_DIM, HIDDEN))
        mat(f"{p}.self_attn.v_proj", (KV_HEADS * HEAD_DIM, HIDDEN))
        mat(f"{p}.self_attn.o_proj", (HIDDEN, HEADS * HEAD_DIM))
        c.bf16(f"{p}.self_attn.q_norm.weight", (HEAD_DIM,), center=1.0, spread=0.1)
        c.bf16(f"{p}.self_attn.k_norm.weight", (HEAD_DIM,), center=1.0, spread=0.1)
        mat(f"{p}.mlp.gate_proj", (INTER, HIDDEN))
        mat(f"{p}.mlp.up_proj", (INTER, HIDDEN))
        mat(f"{p}.mlp.down_proj", (HIDDEN, INTER))

    c.bf16("candidate_selector.hidden_projection.weight", (SELECTOR_RANK, HIDDEN), spread=0.08)
    c.bf16("candidate_selector.predecessor_codebook", (VOCAB, SELECTOR_RANK), spread=0.2)
    c.bf16("candidate_selector.successor_codebook", (VOCAB, SELECTOR_RANK), spread=0.2)

    # For the multi-token acceptance fixture, bias the selector codebooks along the actual
    # positive hidden direction of the draft model so official dflash_generate accepts multiple
    # consecutive drafts per block (exercising multi-row context ingestion and multi-token acceptance).
    if greedy_trajectory is not None:
        cfg["dflash_config"]["selector_top_k"] = VOCAB
        # Make the last layer's residual output strongly positive along channel 0 so h_proj[dim] > 0
        # at every decode position (via positive residual shift in mask embedding / norm weight).
        # Even simpler: evaluate one forward pass of the unaligned draft model to get the actual
        # unit direction of draft_hidden, and align hidden_projection rows to it!
        norm_w = c.values["norm.weight"].clone()
        norm_w[0] = 6.0
        c.tensors["norm.weight"] = norm_w.to(torch.bfloat16)
        c.values["norm.weight"] = c.tensors["norm.weight"].float()
        # Ensure channel 0 of hidden_states is consistently positive across all positions by
        # setting attention_conv & mlp_conv base_kernel[..., 0] = 0 and o_proj[0, :] = 0, down_proj[0, :] = 0
        # so channel 0 passes the mask token's raw embedding sign through unchanged!
        mask_sign = (
            1.0
            if float(
                _raw_input_embeddings(target_model, torch.tensor([[MASK_TOKEN_ID]]), 1.0)
                .detach()[0, 0, 0]
            )
            >= 0
            else -1.0
        )
        for l in range(DRAFT_LAYERS):
            p = f"layers.{l}"
            for proj_name in (f"{p}.self_attn.o_proj.weight", f"{p}.mlp.down_proj.weight"):
                w = c.values[proj_name].clone()
                w[0, :] = 0.0
                c.tensors[proj_name] = w.to(torch.bfloat16)
                c.values[proj_name] = c.tensors[proj_name].float()
        hp = torch.zeros((SELECTOR_RANK, HIDDEN), dtype=torch.bfloat16)
        pred_cb = torch.zeros((VOCAB, SELECTOR_RANK), dtype=torch.bfloat16)
        succ_cb = torch.zeros((VOCAB, SELECTOR_RANK), dtype=torch.bfloat16)
        seen_pred = set()
        for step_idx in range(len(greedy_trajectory) - 1):
            a = int(greedy_trajectory[step_idx])
            b = int(greedy_trajectory[step_idx + 1])
            if a in seen_pred:
                continue
            seen_pred.add(a)
            dim = len(seen_pred) % SELECTOR_RANK
            hp[dim, 0] = 2.0 * mask_sign
            pred_cb[a, dim] = 2.0
            succ_cb[b, dim] = 8.0
        c.tensors["candidate_selector.hidden_projection.weight"] = hp
        c.values["candidate_selector.hidden_projection.weight"] = hp.float()
        c.tensors["candidate_selector.predecessor_codebook"] = pred_cb
        c.values["candidate_selector.predecessor_codebook"] = pred_cb.float()
        c.tensors["candidate_selector.successor_codebook"] = succ_cb
        c.values["candidate_selector.successor_codebook"] = succ_cb.float()

    # Official DFlash2DraftModel stores codebooks as nn.Embedding (`.weight` suffix in state_dict).
    official_values = {}
    for k, v in c.values.items():
        if k in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
            official_values[f"{k}.weight"] = v
        else:
            official_values[k] = v

    draft_model = DFlash2DraftModel(Qwen3Config(**cfg))
    report = draft_model.load_state_dict(official_values, strict=True)
    assert not report.missing_keys and not report.unexpected_keys
    draft_model = draft_model.float().eval()

    save(folder, cfg, c)

    # 1. Exact single-block forward + propose reference after prefill.
    max_new = 18
    with torch.no_grad():
        prefill_out = target_model(
            prompt_ids,
            use_cache=False,
            output_hidden_states=True,
        )
        anchor_id = torch.argmax(prefill_out.logits[:, -1, :], dim=-1)
        target_hidden = extract_context_feature(prefill_out.hidden_states, TARGET_LAYER_IDS)
        start = prompt_ids.shape[1]
        block_ids = torch.full((1, BLOCK_SIZE), MASK_TOKEN_ID, dtype=torch.long)
        block_ids[0, 0] = anchor_id[0]
        noise_emb = _raw_input_embeddings(target_model, block_ids, 1.0)
        pos_ids = torch.arange(0, start + BLOCK_SIZE).unsqueeze(0)
        draft_cache = _make_cache(draft_model.config, BLOCK_SIZE)
        draft_hidden = draft_model(
            target_hidden=target_hidden,
            noise_embedding=noise_emb,
            position_ids=pos_ids,
            past_key_values=draft_cache,
            use_cache=True,
        )[:, 1:, :]
        head = _output_head(target_model)
        draft_logits = draft_model.compute_logits(draft_hidden, head)
        proposed_tokens, _, _ = draft_model.propose(draft_hidden, anchor_id, head, 0.0)

        # 2. Full multi-step official dflash_generate (greedy, lossless verification + acceptance lengths).
        # Note: dflash_generate calls _cuda_time when return_stats=True, so we record acceptance
        # lengths via CPU-safe mirror or monkeypatch _cuda_time to time.perf_counter!
        import dflash.model as dm
        import time

        orig_cuda_time = dm._cuda_time
        dm._cuda_time = time.perf_counter
        try:
            stats = dflash_generate(
                draft_model,
                target=target_model,
                input_ids=prompt_ids,
                max_new_tokens=max_new,
                stop_token_ids=[],
                temperature=0.0,
                return_stats=True,
            )
        finally:
            dm._cuda_time = orig_cuda_time

    ref = {
        "prompt": prompt_ids[0].to(torch.int32).contiguous(),
        "anchor_id": anchor_id.to(torch.int32).contiguous(),
        "draft_hidden": draft_hidden[0].float().contiguous(),
        "draft_logits": draft_logits[0].float().contiguous(),
        "proposed_tokens": proposed_tokens[0].to(torch.int32).contiguous(),
        "output_ids": stats.output_ids[0].to(torch.int32).contiguous(),
        "acceptance_lengths": torch.tensor(stats.acceptance_lengths, dtype=torch.int32),
    }
    save_file(ref, folder / "reference.st")
    mean_acc = sum(stats.acceptance_lengths) / max(len(stats.acceptance_lengths), 1)
    print(
        f"dflash2/{folder.name}: {len(c.tensors)} tensors, "
        f"gen={stats.num_output_tokens} tok, mean_acc={mean_acc:.2f}, "
        f"lengths={stats.acceptance_lengths}"
    )
    return stats.output_ids[0]


def dflash2(folder):
    folder.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(77)
    prompt = torch.randint(3, VOCAB - 2, (1, 14), generator=rng)

    target_nvfp4, _ = _build_target(folder / "target_nvfp4", "nvfp4", seed=201)
    target_int4, _ = _build_target(folder / "target_int4", "int4", seed=202)

    # Also save official logits of target_int4 so we verify INT4 target parity against Transformers!
    with torch.no_grad():
        int4_logits = target_int4(input_ids=prompt).logits[0]
    save_file(
        {
            "tokens": prompt[0].to(torch.int32).contiguous(),
            "logits": int4_logits.float().contiguous(),
        },
        folder / "target_int4" / "reference.st",
    )

    out_ids = _build_drafter(folder / "drafter_bf16", "bf16", 301, target_nvfp4, prompt)
    _build_drafter(folder / "drafter_nvfp4", "nvfp4", 302, target_nvfp4, prompt)
    _build_drafter(folder / "drafter_int4", "int4", 303, target_nvfp4, prompt)
    # Build aligned BF16 drafter using the true target greedy output trajectory.
    _build_drafter(
        folder / "drafter_aligned",
        "bf16",
        304,
        target_nvfp4,
        prompt,
        greedy_trajectory=out_ids[prompt.shape[1] :],
    )
