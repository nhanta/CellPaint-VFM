# CellPaint-VFM

**Do vision foundation models trained on natural images transfer to multichannel fluorescence microscopy?**

Frozen DINOv2 (ViT-S/B/L) vs. a supervised ImageNet ResNet-50 on **BBBC021** (MCF-7 cells, 3 channels: DAPI / β-tubulin / F-actin), evaluated by mechanism-of-action (MoA) retrieval: no fine-tuning, no cell segmentation, no hand-crafted CellProfiler features.

The question is the one asked of astronomical images in recent work on VFMs for scientific imaging: the data are multichannel, off-distribution and physically meaningful per channel. Two channel strategies are compared:

| mode | input to the backbone |
|---|---|
| `rgb` | DAPI, tubulin, actin mapped to R, G, B (one pass) |
| `perchannel` | each channel as a grey image, embedded separately, concatenated (channel-independent) |

## Protocol

1. **Fields → tiles.** Each 1024×1280 field is cut into 256×256 native-resolution tiles. Tiles with almost no DAPI signal are dropped, the rest are resized to 224, and the tile embeddings are averaged per field. ViT features are `[CLS ‖ mean patch tokens]`.
2. **Wells.** Field embeddings are averaged per well.
3. **Normalisation**, done per plate against DMSO wells: `none`, `dmso_z` (z-score), or `tvn` (z-score followed by whitening on DMSO wells).
4. **Treatments.** Each (compound, concentration) is averaged into one profile, giving 103 treatments, 38 compounds and 12 MoAs.
5. **1-NN MoA accuracy (cosine).**
   - **NSC:** the nearest neighbour must be a different compound (103 treatments).
   - **NSCB:** the nearest neighbour must also come from a different batch. Kinase inhibitors and cholesterol-lowering compounds are removed (92 treatments).

## Results

_Filled in from `results/eval/summary.csv` after `job_extract.sh`._

| backbone | mode | norm | dim | NSC | NSCB |
|---|---|---|---|---|---|
| | | | | | |

## Reproduce (Kaggle, one T4)

Build `kaggle/step1_bbbc021.ipynb` with `python kaggle/make_notebook.py`, upload it, set Accelerator = GPU T4 and Internet = On, and run Save & Run All. The notebook fetches only the 3,848 fields used (HTTP range requests into the plate archives, about 16 GB), calibrates each plate on its DMSO fields, extracts 12 configurations in one pass and writes `eval/summary.csv`.

Local test of the evaluation logic, which needs no images (only the BBBC021 CSVs):
`python tests/test_evaluate_synthetic.py <dir with BBBC021 csvs>`

## Layout

```
cpvfm/data.py      metadata join (image ↔ MoA), percentile / per-plate scaling
cpvfm/models.py    frozen timm backbones
cpvfm/remote.py    single files from remote zip archives (HTTP range requests)
fetch_bbbc021.py   fetch only the fields used
calibrate.py       per-plate background and DMSO level (input variants plate, plate_sqrt)
extract.py         field embeddings for many model:mode:input configurations in one pass (GPU)
evaluate.py        well/treatment profiles, normalisation, NSC/NSCB
check_data.py      all 3 channels present for the MoA subset
```

## Data

BBBC021v1 (Caie et al., *Mol. Cancer Ther.* 2010), available from the Broad Bioimage Benchmark Collection; MoA labels from Ljosa et al., *J. Biomol. Screen.* 2013.
