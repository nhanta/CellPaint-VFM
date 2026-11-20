"""Frozen backbones: timm natural-image models and Cell-DINO (cpvfm.celldino).
On Rorqual, timm weights must be cached on the login node first (prepare_env.sh) and compute
nodes run with HF_HUB_OFFLINE=1."""
from __future__ import annotations

import torch

from cpvfm import celldino

MODELS = {
    "resnet50_in1k": "resnet50.a1_in1k",           # supervised ImageNet baseline
    "dinov2_s": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_b": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_l": "vit_large_patch14_dinov2.lvd142m",
    # DINOv3 (LVD-1689M), timm copies are not gated; DINOv3 License applies (research use,
    # acknowledgement required). Prefix tokens = CLS + 4 registers, handled by num_prefix_tokens.
    "dinov3_s": "vit_small_patch16_dinov3.lvd1689m",
    "dinov3_b": "vit_base_patch16_dinov3.lvd1689m",
    "dinov3_l": "vit_large_patch16_dinov3.lvd1689m",
}
# Cell-DINO keys (weights from Meta, loaded from CELLDINO_DIR); not part of the default grid
MODELS.update({k: f"celldino:{k}" for k in celldino.SPECS})
# OpenPhenom (Recursion, non-commercial licence; cpvfm.openphenom); run with tile 256, size 256
MODELS["openphenom"] = "openphenom:recursionpharma/OpenPhenom"

# allowed channel modes per model family
#   rgb, perchannel   natural-image models (3-channel input)
#   perchannel        celldino_ca (one channel at a time, no copy to three channels)
#   native            celldino_hpa, celldino_cp (stains placed in the model's own channels)
MODES = {k: ("rgb", "perchannel") for k in MODELS}
MODES.update({"celldino_ca": ("perchannel",), "celldino_hpa": ("native",), "celldino_cp": ("native",),
              "openphenom": ("native",)})


class Backbone(torch.nn.Module):
    """Returns one vector per input image.
    ViT: concat(CLS, mean patch tokens) as in DINOv2 linear eval. CNN: global avg pool."""

    def __init__(self, key: str, img_size: int = 224):
        super().__init__()
        self.key = key
        self.cell_dino = key in celldino.SPECS
        self.openphenom = key == "openphenom"
        if self.openphenom:
            from cpvfm import openphenom
            self.net = openphenom.build()
            self.is_vit = True
            return
        if self.cell_dino:
            self.net = celldino.build(key, img_size=img_size)
            self.is_vit = True
            self.register_buffer("mean", torch.zeros(1, 1, 1, 1))
            self.register_buffer("std", torch.ones(1, 1, 1, 1))
            return
        import timm

        name = MODELS[key]
        self.is_vit = name.startswith("vit")
        kw = {"img_size": img_size} if self.is_vit else {}
        self.net = timm.create_model(name, pretrained=True, num_classes=0, **kw).eval()
        cfg = self.net.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x in [0,1], (B,C,S,S)
        if self.cell_dino:
            x = celldino.self_normalise(x)
        else:
            x = (x - self.mean) / self.std
        if self.is_vit:
            t = self.net.forward_features(x)
            cls = t[:, 0]
            patches = t[:, self.net.num_prefix_tokens:].mean(1)
            return torch.cat([cls, patches], 1)
        return self.net(x)

    @torch.no_grad()
    def embed(self, x3: torch.Tensor, mode: str) -> torch.Tensor:
        """x3: (B, 3, S, S) BBBC021 stains in [0, 1]."""
        if mode == "rgb":
            return self(x3)
        if mode == "perchannel":
            if self.cell_dino:  # channel-adaptive model: one channel per pass
                return torch.cat([self(x3[:, k:k + 1]) for k in range(x3.shape[1])], 1)
            return torch.cat([self(x3[:, k:k + 1].expand(-1, 3, -1, -1)) for k in range(x3.shape[1])], 1)
        if mode == "native":
            if self.openphenom:
                from cpvfm import openphenom
                return openphenom.embed(self.net, x3)
            return self(celldino.to_model_channels(self.key, x3))
        raise ValueError(mode)
