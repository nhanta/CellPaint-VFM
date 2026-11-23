"""Cell-DINO backbones (Meta, PLoS Comput Biol 2025) loaded into timm VisionTransformer.

Weights: FAIR Noncommercial Research License (research only, not redistributed, not for
Sevplate). The checkpoints use the DINOv2 layout with chunked blocks ("blocks.<chunk>.<i>.")
and LayerScale; timm uses "blocks.<i>." with the same parameter names, so only the chunk index
is removed. tests/check_celldino.py compares the outputs with the official DINOv2 code.

Input handling follows the official inference notebook: every image is normalised per channel
by its own mean and standard deviation ("self normalisation"). Channels that a dataset lacks
are filled with zeros, which stay zero after self normalisation.

BBBC021 channels (DNA, tubulin, actin) are mapped as follows.
  celldino_ca    channel-adaptive ViT-L/16, one channel at a time (bag of channels): each stain
                 is embedded separately and the embeddings are concatenated; no channel order.
  celldino_hpa   HPA FoV ViT-L/16, 4 channels. Assumed order (HPA image convention, red, green,
                 blue, yellow): microtubules, protein, nucleus, endoplasmic reticulum.
                 Mapping: tubulin -> 0, DNA -> 2, others zero. The order is not stated in the
                 Cell-DINO code or paper.
  celldino_cp    Cell Painting ViT-S/8, 5 channels. Assumed order DNA, ER, RNA, AGP, Mito.
                 Mapping: DNA -> 0, actin -> 3 (AGP contains phalloidin), others zero. The order
                 is not stated in the Cell-DINO code or paper.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

SPECS = {
    # key: (file, embed_dim, depth, heads, patch, img_size, in_chans)
    "celldino_ca": ("channel_adaptive_dino_vitl16_pretrain_cells-ef7c17ff.pth", 1024, 24, 16, 16, 224, 1),
    "celldino_hpa": ("cell_dino_vitl16_pretrain_hpa_fov-3505c6c0.pth", 1024, 24, 16, 16, 224, 4),
    "celldino_cp": ("cell_dino_vits8_pretrain_cp-37d20e9c.pth", 384, 12, 6, 8, 128, 5),
}
# position in the model input of BBBC021 channels (DNA, tubulin, actin); None = not used
CHANNEL_MAP = {
    "celldino_hpa": (2, 0, None),
    "celldino_cp": (0, None, 3),
}


def weights_dir() -> Path:
    return Path(os.environ.get("CELLDINO_DIR", Path(__file__).resolve().parents[1] / "weights" / "cell_dino"))


def convert_state_dict(sd: dict) -> dict:
    """blocks.<chunk>.<i>.* -> blocks.<i>.*; drop mask_token (training only)."""
    out = {}
    for k, v in sd.items():
        if k == "mask_token":
            continue
        parts = k.split(".")
        if parts[0] == "blocks" and len(parts) > 3 and parts[1].isdigit() and parts[2].isdigit():
            k = ".".join(["blocks", parts[2]] + parts[3:])
        out[k] = v
    return out


def build(key: str, img_size: int | None = None, path: str | Path | None = None):
    from timm.models.vision_transformer import VisionTransformer

    file, dim, depth, heads, patch, size, in_chans = SPECS[key]
    net = VisionTransformer(img_size=img_size or size, patch_size=patch, in_chans=in_chans,
                            embed_dim=dim, depth=depth, num_heads=heads, mlp_ratio=4,
                            qkv_bias=True, init_values=1.0, num_classes=0,
                            dynamic_img_size=True)
    # A fine-tuned (LoRA-merged) model can replace the released weights for one key:
    # set <KEY>_WEIGHTS, e.g. CELLDINO_CA_WEIGHTS=/kaggle/tmp/ca_phys.pth (timm key layout).
    path = path or os.environ.get(key.upper() + "_WEIGHTS") or weights_dir() / file
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    sd = convert_state_dict(sd)
    if "pos_embed" in sd and sd["pos_embed"].shape != net.pos_embed.shape:
        from timm.layers import resample_abs_pos_embed
        g = (img_size or size) // patch
        sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], (g, g), num_prefix_tokens=1)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{key}: missing {missing[:5]} unexpected {unexpected[:5]}")
    return net.eval()


def self_normalise(x: torch.Tensor) -> torch.Tensor:
    """Per image and channel: subtract the mean, divide by the standard deviation."""
    m = x.mean((-2, -1), keepdim=True)
    s = x.std((-2, -1), unbiased=False, keepdim=True)
    return (x - m) / (s + 1e-7)


def to_model_channels(key: str, x3: torch.Tensor) -> torch.Tensor:
    """(B, 3, S, S) BBBC021 stains -> (B, in_chans, S, S) with zeros for missing channels."""
    in_chans = SPECS[key][6]
    out = x3.new_zeros(x3.shape[0], in_chans, *x3.shape[2:])
    for src, dst in enumerate(CHANNEL_MAP[key]):
        if dst is not None:
            out[:, dst] = x3[:, src]
    return out
