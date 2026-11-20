"""Check that cpvfm.celldino (timm) reproduces the official DINOv2 Cell-DINO code.

  python tests/check_celldino.py <path to dinov2 repo (dinov2-main)> [keys...]

For each model, builds the official network (dinov2.models.vision_transformer, same arguments
as dinov2/hub/cell_dino/backbones.py), loads the checkpoint with strict=True, and compares the
final-norm class token and patch tokens with the timm version on the same random input at the
native image size. Prints the maximum absolute difference.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, sys.argv[1])
from cpvfm import celldino  # noqa: E402
from dinov2.models import vision_transformer as vits  # noqa: E402

ARCH = {"celldino_ca": ("vit_large", True), "celldino_hpa": ("vit_large", False),
        "celldino_cp": ("vit_small", False)}
keys = sys.argv[2:] or list(ARCH)
torch.manual_seed(0)
for key in keys:
    file, dim, depth, heads, patch, size, in_chans = celldino.SPECS[key]
    arch, ca = ARCH[key]
    ref = vits.__dict__[arch](img_size=size, patch_size=patch, init_values=1.0, ffn_layer="mlp",
                              block_chunks=4, num_register_tokens=0, interpolate_antialias=False,
                              interpolate_offset=0.1, channel_adaptive=ca, in_chans=in_chans)
    sd = torch.load(celldino.weights_dir() / file, map_location="cpu", weights_only=True)
    ref.load_state_dict(sd, strict=True)
    ref.eval()
    ours = celldino.build(key)
    x = celldino.self_normalise(torch.rand(2, in_chans, size, size))
    with torch.no_grad():
        r = ref.forward_features(x)
        o = ours.forward_features(x)
    d_cls = (r["x_norm_clstoken"] - o[:, 0]).abs().max().item()
    d_patch = (r["x_norm_patchtokens"] - o[:, 1:]).abs().max().item()
    scale = r["x_norm_patchtokens"].abs().mean().item()
    print(f"{key}: max|diff| cls {d_cls:.2e}  patch {d_patch:.2e}  (mean |token| {scale:.2f})")
