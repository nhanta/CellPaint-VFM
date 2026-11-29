# BBBC021 field embeddings for CellPaint-VFM

Field embeddings of the BBBC021 test set used in the manuscript
*Batch-effect correction for foundation-model cell profiling with an image formation model*
(Van Nhan Ta and Thi Hong Minh Nguyen). Code, per-treatment predictions and instructions:
<https://github.com/nhanta/CellPaint-VFM>.

With these files, every plate and batch probe (Tables 2 and 4), the cosine-similarity figure (Fig. 3),
the profile normalisations and the checks of Sections 3.3 and 3.4 can be recomputed on a CPU,
without the images, the model weights or a GPU.

## Content

`embeddings/` mirrors the `results/` folder of the code repository, so the archive can be unpacked
into the repository root and the scripts run unchanged (`python leak_all_local.py`,
`python batch_leak.py`, `python make_figures.py`, `python evaluate.py <file>.npz`).

37 embedding files, listed in `MANIFEST.csv` with model, input, fine-tuning state, size, licence of the
model and MD5 checksum:

- frozen natural-image models: DINOv2 ViT-S/14, ViT-B/14, ViT-L/14, DINOv3 ViT-S/16, ViT-B/16, ViT-L/16
  and ResNet-50, in colour and per-channel mode, with percentile scaling; DINOv2 ViT-B/14 also with
  per-plate scaling and its square root;
- frozen Cell-DINO models: channel-adaptive (CA), HPA and Cell Painting (CP), with percentile scaling;
  CA and HPA also with per-plate scaling and its square root;
- the channel-adaptive Cell-DINO model fine-tuned with re-imaged tiles and with standard augmentations:
  three runs on the original training set (`kaggle_step2/{v2,s1,s2}`) and the training-set size and
  diversity experiment (`kaggle_step3/{a,b,c}`).

The OpenPhenom embeddings are not included. Under the Recursion Non-Commercial End User License
Agreement they are Derivative Technology and may be shared only under a licence essentially equivalent
to that agreement; they can be recreated with the code repository.

## Format

Each `<name>.npz` contains

| key | shape | content |
|---|---|---|
| `emb` | (3848, d) float32 | one embedding per field: mean over the tiles of the field |
| `row` | (3848,) int64 | row of `<name>_meta.csv` for each embedding |
| `n_tiles` | (3848,) int64 | number of tiles kept for the field |
| `config` | string (JSON) | extraction settings (model:mode:input, tile size, input size, thresholds) |

`<name>_meta.csv` gives for each field the plate, well, replicate, batch (week), compound,
concentration, MoA label, whether it is a DMSO control, and the original image file names.
The 3,848 fields are the 2,528 fields of the 103 MoA-labelled treatments and the 1,320 DMSO fields
on the same 55 plates.

```python
import numpy as np, pandas as pd
z = np.load("embeddings/results/kaggle_step1/celldino/emb/celldino_ca_perchannel_pct_t256.npz")
meta = pd.read_csv("embeddings/results/kaggle_step1/celldino/emb/celldino_ca_perchannel_pct_t256_meta.csv")
meta = meta.iloc[z["row"]].reset_index(drop=True)   # aligned with z["emb"]
```

## Licence and conditions of use

The embeddings are released under the Creative Commons Attribution-NonCommercial 4.0 International
licence (CC BY-NC 4.0), for non-commercial research use. In addition:

- Embeddings of the Cell-DINO models, frozen or fine-tuned, are outputs of models released by Meta under
  the FAIR Noncommercial Research License. Its Section 1(b)(i) restricts the use of outputs and results
  to non-commercial research. A copy is in `LICENSES/`.
- Embeddings of the DINOv3 models are outputs of models released under the DINOv3 License (copy in
  `LICENSES/`). DINOv2 and the timm ResNet-50 are released under Apache-2.0 (copies in `LICENSES/`).
- The images are from BBBC021v1 (Caie et al., Mol. Cancer Ther. 2010), available from the Broad
  Bioimage Benchmark Collection (Ljosa et al., Nat. Methods 2012), with MoA labels from Ljosa et al.,
  J. Biomol. Screen. 2013. Please cite these works when using the embeddings.

The embeddings are provided as is, without warranty of any kind.

## Citation

Please cite the manuscript (preprint reference to be added) and this dataset.
