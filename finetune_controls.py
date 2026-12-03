"""Controls for the fine-tuning with re-imaged tiles (new script; the published scripts are unchanged).

The training is that of finetune_jump_v2.py (same data handling, model, LoRA, objective, optimiser and
schedule). Only the modified tile shown to the adapted model changes, chosen with --view:

  std_rescale  the standard augmentations of finetune_jump.std_aug, followed by the percentile scaling
               to [0, 1]. In the published control the augmentations come after the scaling and the tile
               is not scaled again, whereas a re-imaged tile is scaled as the last step. This view gives
               the control the same last step as re-imaging.
  thin         re-imaging with Poisson thinning only (kept fraction log-uniform in 0.003 to 1)
  blur         re-imaging with the extra blur only (sigma 0 to 2 pixels)
  xtalk        re-imaging with crosstalk between neighbouring channels only (0 to 5 %)
  illum        re-imaging with uneven illumination only (amplitude 0 to 0.25)
  camera       re-imaging with the new gain, offset and read noise only

In the single-step views every other step of cpvfm.physics.physics_view is set to its neutral value
(all photons kept, no blur, no crosstalk, flat illumination, the gain of the plate, offset 0, no read
noise). The ranges of the active step are those of DEFAULT_TARGET.

  python finetune_controls.py --view thin --plates original8 --fields-per-plate 96 \
      --cache-dir /tmp/jump_E0 --out /tmp/ca_thin.pth --log /kaggle/working/controls
"""
from __future__ import annotations

import sys

import numpy as np
import torch

import finetune_jump_v2 as v2
from cpvfm.physics import DEFAULT_TARGET, physics_view
from finetune_jump import std_aug, to_unit

NEUTRAL = dict(thin=(1.0, 1.0), thin_log=True, blur=(0.0, 0.0), xtalk=(0.0, 0.0), illum=(0.0, 0.0),
               gain=(1.0, 1.0), offset=(0.0, 0.0), read=(0.0, 0.0))
STEP_KEYS = {"thin": ["thin"], "blur": ["blur"], "xtalk": ["xtalk"], "illum": ["illum"],
             "camera": ["gain", "offset", "read"]}
VIEWS = ["std_rescale"] + list(STEP_KEYS)


def target_for(view: str) -> dict:
    """Ranges of physics_view with only the steps of `view` active."""
    t = dict(NEUTRAL)
    for k in STEP_KEYS[view]:
        t[k] = DEFAULT_TARGET[k]
    return t


def make_view(view: str, tile: np.ndarray, c: int, gain, offset, rng) -> np.ndarray:
    """Modified version of channel c of a raw tile (C, H, W), scaled to [0, 1]."""
    if view == "std_rescale":
        return to_unit(std_aug(to_unit(tile[c].astype(np.float64)), rng))
    return to_unit(physics_view(tile, gain, offset, rng, target_for(view))[c])


class Tiles(v2.Tiles):
    """finetune_jump_v2.Tiles with the modified tile chosen by `view`."""
    view = None

    def __getitem__(self, i):
        if self.tiles is None:
            self.tiles = np.load(self.cache_dir / "tiles.npy", mmap_mode="r")
        t, c = int(self.idx[i // 5]), i % 5
        rng = np.random.default_rng((self.seed, 10**7, t, c)) if self.fixed else self.rng
        tile = np.asarray(self.tiles[t])
        clean = to_unit(tile[c].astype(np.float64))
        p = self.plate[t]
        view = make_view(self.view, tile, c, self.gain[p], self.offset[p], rng)
        k, flip = rng.integers(4), rng.random() < 0.5
        clean, view = np.rot90(clean, k), np.rot90(view, k)
        if flip:
            clean, view = clean[:, ::-1], view[:, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(clean, np.float32))[None],
                torch.from_numpy(np.ascontiguousarray(view, np.float32))[None])


def main():
    argv = sys.argv[1:]
    assert "--view" in argv and "--variant" not in argv, "give --view, not --variant"
    i = argv.index("--view")
    view = argv[i + 1]
    assert view in VIEWS, f"--view must be one of {VIEWS}"
    rest = argv[:i] + argv[i + 2:]
    if "--tag" not in rest:
        rest += ["--tag", view]
    # finetune_jump_v2.main names its files after --variant; it is only a label here
    sys.argv = [sys.argv[0], "--variant", "std" if view == "std_rescale" else "phys"] + rest
    Tiles.view = view
    v2.Tiles = Tiles
    print(f"[controls] view = {view}", flush=True)
    v2.main()


if __name__ == "__main__":
    main()
