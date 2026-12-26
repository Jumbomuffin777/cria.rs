"""Small checkpoints with random weights, for tools/tiny_reference.py."""

import json

import torch
from safetensors.torch import save_file

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


class Checkpoint:
    """Published tensors, and the values they stand for."""

    def __init__(self, seed):
        self.random = torch.Generator().manual_seed(seed)
        self.tensors = {}
        self.values = {}

    def integers(self, low, high, shape):
        return torch.randint(low, high, shape, generator=self.random)

    def nvfp4(self, name, shape, factor, one=(1,)):
        """Two codes per byte, the even column in the low bits. One E4M3 scale per 16 codes, and one
        factor per tensor."""
        rows, columns = shape
        codes = self.integers(0, 16, (rows, columns))
        # Between 0.5 and 2
        scales = self.integers(0x30, 0x41, (rows, columns // 16)).to(torch.uint8)
        scales = scales.view(torch.float8_e4m3fn)
        self.tensors[f"{name}.weight"] = (codes[:, 1::2] << 4 | codes[:, 0::2]).to(torch.uint8)
        self.tensors[f"{name}.weight_scale"] = scales
        self.tensors[f"{name}.weight_scale_2"] = torch.full(one, factor, dtype=torch.float32)
        scale = (scales.float() * factor).repeat_interleave(16, dim=1)
        self.values[f"{name}.weight"] = E2M1[codes] * scale

    def fractional_q4(self, name, shape, scale_spread=0.015):
        """Affine unsigned 4-bit codes (`fractional_q4`, gs=256): w = (q + offset) * scale."""
        rows, columns = shape
        assert columns % 256 == 0, f"{name}: columns {columns} must be multiple of 256"
        codes = self.integers(0, 16, (rows, columns))
        groups = columns // 256
        scales = (scale_spread * (0.5 + torch.rand((rows, groups), generator=self.random))).to(
            torch.float16
        )
        offsets = (-7.5 + 1.5 * (torch.rand((rows, groups), generator=self.random) * 2 - 1)).to(
            torch.float16
        )
        self.tensors[f"{name}.weight_packed"] = (codes[:, 1::2] << 4 | codes[:, 0::2]).to(
            torch.uint8
        )
        self.tensors[f"{name}.weight_scale"] = scales
        self.tensors[f"{name}.weight_offset"] = offsets
        s = scales.float().repeat_interleave(256, dim=1)
        o = offsets.float().repeat_interleave(256, dim=1)
        self.values[f"{name}.weight"] = (codes.float() + o) * s

    def mxfp4(self, name, shape):
        """Two codes per byte like NVFP4, and the exponent of a power of two per 32 codes."""
        rows, columns = shape
        codes = self.integers(0, 16, (rows, columns))
        # Between 1/32 and 1/8
        exponents = self.integers(122, 125, (rows, columns // 32)).to(torch.uint8)
        self.tensors[f"{name}.weight"] = (codes[:, 1::2] << 4 | codes[:, 0::2]).to(torch.uint8)
        self.tensors[f"{name}.weight_scale"] = exponents
        scale = exponents.view(torch.float8_e8m0fnu).float().repeat_interleave(32, dim=1)
        self.values[f"{name}.weight"] = E2M1[codes] * scale

    def fp8(self, name, shape, lines):
        """E4M3 codes, and a power of two for every 32 columns of `lines` rows."""
        rows, columns = shape
        codes = (torch.rand(shape, generator=self.random) * 2 - 1) * 448
        codes = codes.to(torch.float8_e4m3fn)
        # The largest values are 0.1 to 0.4.
        exponents = self.integers(115, 118, (-(-rows // lines), columns // 32)).to(torch.uint8)
        scales = exponents.view(torch.float8_e8m0fnu)
        self.tensors[f"{name}.weight"], self.tensors[f"{name}.scale"] = codes, scales
        scale = scales.float().repeat_interleave(lines, 0)[:rows].repeat_interleave(32, 1)
        self.values[f"{name}.weight"] = codes.float() * scale

    def bf16(self, name, shape, center=0.0, spread=0.1):
        noise = torch.rand(shape, generator=self.random) * 2 - 1
        value = (center + spread * noise).to(torch.bfloat16)
        self.tensors[name] = value
        self.values[name] = value.float()

    def f32(self, name, shape, spread, center=0.0):
        value = center + (torch.rand(shape, generator=self.random) * 2 - 1) * spread
        self.tensors[name] = self.values[name] = value

    def load_into(self, model, unused=()):
        """Give the official model these values. Every parameter must get one."""
        report = model.load_state_dict(self.values, strict=False)
        missing = [n for n in report.missing_keys if not n.startswith(tuple(unused))]
        assert not missing and not report.unexpected_keys, (missing, report.unexpected_keys)
        return model.float().eval()


def save(folder, config, checkpoint, config_name="config.json"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / config_name).write_text(json.dumps(config, indent=1), encoding="utf-8")
    tensors = {n: t.contiguous() for n, t in checkpoint.tensors.items()}
    save_file(tensors, folder / "model.safetensors", metadata={"format": "pt"})


def write(folder, config, checkpoint, tokens, logits, config_name="config.json", **others):
    save(folder, config, checkpoint, config_name)
    reference = {"tokens": tokens.to(torch.int32)}
    for name, value in {"logits": logits, **others}.items():
        reference[name] = value.float().contiguous()
    # Another extension, because every `.safetensors` file belongs to the checkpoint
    save_file(reference, folder / "reference.st")
    count, largest = len(checkpoint.tensors), logits.abs().max()
    print(f"{folder.name}: {count} tensors, {len(tokens)} tokens, logits up to {largest:.2f}")
