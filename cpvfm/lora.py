"""Minimal LoRA (Hu et al., ICLR 2022) for timm vision transformers.

Each wrapped nn.Linear computes W x + (alpha / r) * B A x with A, B trainable and W frozen.
B starts at zero, so the wrapped model equals the pretrained one before training.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale

    def merged(self) -> nn.Linear:
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            lin.weight.copy_(self.base.weight + self.scale * (self.B @ self.A))
            if self.base.bias is not None:
                lin.bias.copy_(self.base.bias)
        return lin


def add_lora(vit: nn.Module, r: int = 8, alpha: float = 16.0, targets=("qkv", "proj")) -> nn.Module:
    """Freeze the whole ViT and wrap attention qkv / proj of every block with LoRA."""
    for p in vit.parameters():
        p.requires_grad_(False)
    for blk in vit.blocks:
        for name in targets:
            setattr(blk.attn, name, LoRALinear(getattr(blk.attn, name), r, alpha))
    return vit


def merge_lora(vit: nn.Module) -> nn.Module:
    """Replace every LoRALinear by a plain nn.Linear with the merged weight (in place)."""
    for blk in vit.blocks:
        for name, mod in list(blk.attn.named_children()):
            if isinstance(mod, LoRALinear):
                setattr(blk.attn, name, mod.merged())
    return vit


def trainable(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]
