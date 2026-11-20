"""OpenPhenom (Recursion CA-MAE ViT-S/16, channel-agnostic) as a frozen backbone.

Weights and model code: huggingface.co/recursionpharma/OpenPhenom, Recursion Non-Commercial End
User License Agreement (non-commercial research only; attribution text required in the paper;
must not be used for any commercial program or commercial AI model, so never in Sevplate).

Preprocessing of the released model (huggingface_mae.py, MAEModel.predict):
  uint8 pixels -> /255 -> nn.InstanceNorm2d(affine=False)
i.e. every image and channel is standardised by its own mean and standard deviation, as in
Cell-DINO. Input is 256x256 at native resolution (patch 16, 256 tokens per channel), so this model
is run with tile 256 and size 256 (no resizing).

Embedding: return_channelwise_embeddings=True gives, for each channel, the mean of its patch tokens
(384 values), concatenated over the three BBBC021 stains (1152 values), which matches the
"mean of patch tokens" part of the embedding used for the other vision transformers.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import torch

REPO = "recursionpharma/OpenPhenom"
PKG = "openphenom_hf"


def build():
    from huggingface_hub import snapshot_download

    src = Path(snapshot_download(REPO, allow_patterns=["*.py", "*.json", "*.safetensors", "LICENSE"]))
    # the repo uses relative imports, so load it as a package
    root = Path(tempfile.gettempdir()) / "openphenom_pkg"
    pkg = root / PKG
    pkg.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.py"):
        shutil.copy(f, pkg / f.name)
    (pkg / "__init__.py").touch()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from openphenom_hf.huggingface_mae import MAEModel  # noqa: E402

    model = MAEModel.from_pretrained(str(src)).eval()
    model.return_channelwise_embeddings = True
    return model


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """[0, 1] float -> uint8 as expected by MAEModel.predict (quantisation as in the released code)."""
    return (x.float().clamp(0, 1) * 255).round().to(torch.uint8)


@torch.no_grad()
def embed(model, x3: torch.Tensor) -> torch.Tensor:
    """x3: (B, 3, 256, 256) BBBC021 stains in [0, 1]; all stains in one pass (channel-agnostic)."""
    assert x3.shape[-1] == 256 and x3.shape[-2] == 256, "OpenPhenom expects 256x256 tiles"
    return model.predict(to_uint8(x3))
