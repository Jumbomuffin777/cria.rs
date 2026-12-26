"""Write small checkpoints in the layout of published models, with the logits of the official code.

    python tools/tiny_reference.py OUT_DIR [family ...]

Every family gets a folder with its configuration, `model.safetensors` and `reference.st`. The weights
are random codes in the published format. The official model computes in float32 with exactly the values
that the codes stand for, decoded here and not by cria.rs. The reference holds a sequence of tokens and
the logits after each of them.

Models with a loop also get the logits with other numbers of passes, and with keys and values that all
passes share. For models with draft layers there are their logits after each token and the one that
follows, and then after one more.

Needs the packages in tools/requirements-reference.txt. The official code of some families is not in a
release of Transformers yet. They only run by name, with other requirements installed on top:
tools/requirements-hy4.txt for `hy_v4_flash`, and tools/requirements-glm5.txt for `glm_loop`.
"""

import re
import sys
from pathlib import Path

import torch

from tiny_checkpoint import Checkpoint, write


def muse_glimmer(folder):
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    layers, hidden, vocab = 4, 64, 96
    theta = 500000.0
    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": layers,
            "intermediate_size": 96,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": False,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            # Large enough for the cap to matter
            "output_multiplier": 4.0,
            "final_logit_softcapping": 20.0,
            "sliding_window": 6,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "layer_rope_theta": [theta] * 3 + [0],
            "rope_parameters": {"rope_type": "default", "rope_theta": theta},
            "hidden_activation": "silu",
            "attention_bias": False,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
    }
    vision = {"num_hidden_layers": 1, "hidden_size": 32, "num_attention_heads": 2}
    vision |= {"intermediate_size": 32, "patch_size": 2}
    c = Checkpoint(15)
    text = "model.language_model"
    c.nvfp4(f"{text}.embed_tokens", (vocab, hidden), 0.03)
    c.nvfp4("lm_head", (vocab, hidden), 0.03)
    for i in range(layers):
        layer = f"{text}.layers.{i}"
        # Projections that are served as one share their factor.
        for name, size in [("q", 128), ("k", 64), ("v", 64), ("gate", 128)]:
            c.nvfp4(f"{layer}.self_attn.{name}_proj", (size, hidden), 0.02 + 0.001 * i)
        c.nvfp4(f"{layer}.self_attn.o_proj", (hidden, 128), 0.025)
        for name in ["gate", "up"]:
            c.nvfp4(f"{layer}.mlp.{name}_proj", (96, hidden), 0.021, ())
        c.nvfp4(f"{layer}.mlp.down_proj", (hidden, 96), 0.022, ())
        for name in ["gate", "up", "down"]:
            c.tensors[f"{layer}.mlp.{name}_proj.input_scale"] = torch.tensor(0.01)
        for name in ["input", "post_attention", "pre_feedforward", "post_feedforward"]:
            c.bf16(f"{layer}.{name}_layernorm.weight", (hidden,))
    c.bf16(f"{text}.norm.weight", (hidden,), center=1.0)
    model = MuseGlimmerForConditionalGeneration._from_config(
        MuseGlimmerConfig(**config, vision_config=vision), attn_implementation="eager"
    )
    c.load_into(model, unused=["model.vision_"])
    for name, value in model.state_dict().items():
        if name.startswith("model.vision_"):
            c.tensors[name] = value.to(torch.bfloat16)
    tokens = c.integers(0, vocab, (50,))
    with torch.no_grad():
        logits = model(input_ids=tokens[None]).logits[0]
    write(folder, config, c, tokens, logits)


def nemotron_h(folder):
    from transformers import NemotronHConfig, NemotronHForCausalLM

    hidden, vocab, experts = 64, 96, 8
    pattern = "MEM*E-"
    config = {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "num_hidden_layers": len(pattern),
        "hybrid_override_pattern": pattern,
        "layer_norm_epsilon": 1e-5,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": False,
        "residual_in_fp32": False,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "attention_bias": False,
        "sliding_window": None,
        "mamba_num_heads": 4,
        "mamba_head_dim": 16,
        "ssm_state_size": 32,
        "n_groups": 2,
        "conv_kernel": 4,
        "chunk_size": 16,
        "use_conv_bias": True,
        "use_bias": False,
        "mamba_hidden_act": "silu",
        "intermediate_size": 96,
        "mlp_hidden_act": "relu2",
        "mlp_bias": False,
        "n_routed_experts": experts,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": 64,
        "moe_shared_expert_intermediate_size": 96,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
    }
    c = Checkpoint(16)
    c.bf16("backbone.embeddings.weight", (vocab, hidden), spread=1.0)
    c.bf16("lm_head.weight", (vocab, hidden), spread=0.2)
    c.bf16("backbone.norm_f.weight", (hidden,), center=1.0)
    for i, kind in enumerate(pattern):
        layer = f"backbone.layers.{i}"
        c.bf16(f"{layer}.norm.weight", (hidden,), center=1.0)

        def matrix(name, rows, columns, spread=0.2):
            c.bf16(f"{layer}.mixer.{name}.weight", (rows, columns), spread=spread)

        if kind == "M":
            matrix("in_proj", 64 + 192 + 4, hidden)
            matrix("out_proj", hidden, 64)
            c.bf16(f"{layer}.mixer.conv1d.weight", (192, 1, 4), spread=0.5)
            c.bf16(f"{layer}.mixer.conv1d.bias", (192,))
            c.bf16(f"{layer}.mixer.A_log", (4,), center=0.5, spread=0.5)
            c.bf16(f"{layer}.mixer.D", (4,), center=1.0)
            c.bf16(f"{layer}.mixer.dt_bias", (4,), center=-3.0, spread=1.0)
            c.bf16(f"{layer}.mixer.norm.weight", (64,), center=1.0)
        elif kind == "*":
            for name, size in [("q", 128), ("k", 64), ("v", 64)]:
                matrix(f"{name}_proj", size, hidden)
            matrix("o_proj", hidden, 128)
        elif kind == "-":
            matrix("up_proj", 96, hidden)
            matrix("down_proj", hidden, 96)
        else:
            # The choice of experts needs clear margins, or rounding would decide it.
            matrix("gate", experts, hidden, spread=0.6)
            c.f32(f"{layer}.mixer.gate.e_score_correction_bias", (experts,), 0.05)
            matrix("shared_experts.up_proj", 96, hidden)
            matrix("shared_experts.down_proj", hidden, 96)
            for e in range(experts):
                matrix(f"experts.{e}.up_proj", 64, hidden)
                matrix(f"experts.{e}.down_proj", hidden, 64)
    # Transformers has another prefix, and one tensor for all experts of a layer.
    official, stacks = {}, {}
    for name, value in c.values.items():
        name = name.replace("backbone.", "model.", 1)
        found = re.fullmatch(r"(.*\.experts)\.(\d+)\.(\w+)\.weight", name)
        if found:
            stacks.setdefault(f"{found[1]}.{found[3]}", {})[int(found[2])] = value
        else:
            official[name] = value
    for name, parts in stacks.items():
        official[name] = torch.stack([parts[e] for e in range(experts)])
    c.values = official
    model = NemotronHForCausalLM._from_config(
        NemotronHConfig(**config), attn_implementation="eager"
    )
    c.load_into(model)
    tokens = c.integers(0, vocab, (50,))
    with torch.no_grad():
        logits = model(input_ids=tokens[None], use_cache=False).logits[0]
    write(folder, config, c, tokens, logits)


def dory2(folder):
    import tiny_dory2

    tiny_dory2.dory2(folder)


def nemochonk(folder):
    import tiny_nemochonk

    tiny_nemochonk.nemochonk(folder, large=False)


def nemochonk_flash(folder):
    import tiny_nemochonk

    tiny_nemochonk.nemochonk(folder, large=True)


def deepseek_v41(folder):
    import tiny_deepseek

    tiny_deepseek.deepseek_v41(folder)


def hy_v4_flash(folder):
    import tiny_hy4

    tiny_hy4.hy_v4_flash(folder)


def glm_loop(folder):
    import tiny_glm5

    tiny_glm5.glm_loop(folder)


def dflash2(folder):
    import tiny_dflash2

    tiny_dflash2.dflash2(folder)


RELEASED = [muse_glimmer, nemotron_h, dory2, nemochonk, nemochonk_flash, deepseek_v41]
FAMILIES = {f.__name__: f for f in [*RELEASED, hy_v4_flash, glm_loop, dflash2]}


def main():
    out = Path(sys.argv[1])
    for name in sys.argv[2:] or [f.__name__ for f in RELEASED]:
        FAMILIES[name](out / name)


if __name__ == "__main__":
    main()
