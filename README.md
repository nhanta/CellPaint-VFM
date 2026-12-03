# CellPaint-VFM

**Batch-effect correction for foundation-model cell profiling with an image formation model**

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
[![Lean 4](https://img.shields.io/badge/proofs-Lean%204%20%2B%20Mathlib-purple.svg)](lean/README.md)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.11.30.770129-b31b1b.svg)](https://doi.org/10.64898/2026.11.30.770129)

Code, per-treatment predictions and machine-checked proofs for the [bioRxiv preprint](https://doi.org/10.64898/2026.11.30.770129) of the same title.

Cells treated identically but imaged on two different plates can receive different profiles. This is a *batch effect*. We model how a fluorescence image is formed, with Poisson-distributed photoelectron counts, a plate-dependent photon budget, gain, offset, read noise, blur and crosstalk. The model is used to re-image [JUMP Cell Painting](https://jump-cellpainting.broadinstitute.org/) fields as if they had been recorded on other plates. The channel-adaptive Cell-DINO model is then fine-tuned with low-rank adapters (LoRA), so that a re-imaged tile keeps an embedding close to that of the recorded tile. Everything is evaluated by mechanism-of-action (MoA) retrieval on **BBBC021**, which is never used for fine-tuning.

<p align="center">
  <img src="assets/fig_method.png" alt="Method overview: image formation model, fine-tuning with re-imaged JUMP tiles, model architecture with LoRA, and evaluation on BBBC021" width="100%">
</p>

*Figure 2 of the manuscript.* (a) The image formation model. Solid boxes are parameters that act as an affine map on the expected image. (b) Fine-tuning on JUMP. A frozen reference model embeds the recorded tile, and the model with LoRA embeds the same tile re-imaged with (a). (c) Architecture of Cell-DINO CA with LoRA on the attention projections. (d) Evaluation on BBBC021, with the three corrections (1)–(3) shown in green.

## Main results

MoA accuracy (percent) of the channel-adaptive Cell-DINO model on BBBC021 (Table 1 of the manuscript). Fine-tuned values are means over three training runs. The plate probe is the accuracy of predicting the plate from DMSO embeddings (Table 4).

| Model | Raw NSC | Raw NSCB | Pooled TVN NSC | Pooled TVN NSCB | Plate probe ↓ |
|---|---:|---:|---:|---:|---:|
| Frozen | 81.6 | 67.4 | 97.1 | 92.4 | 63.5 |
| Fine-tuned, standard augmentations | 83.5 | 69.9 | 98.1 | 94.2 | 59.8 |
| **Fine-tuned, re-imaging** | **90.6** | **72.8** | 98.1 | 94.6 | **57.1** |

- With raw profiles, fine-tuning with re-imaging raises NSC accuracy from 81.6% to 90.6%. It beats fine-tuning with standard augmentations in all three runs (exact McNemar test, p ≤ 0.016). The DMSO embeddings also carry less plate information (plate probe; chance level 1.8%). The 9 or 10 treatments corrected relative to the frozen model belong to three or four compounds (six are the six concentrations of AZ-A), so at the level of compounds the gain is not significant (`results/cluster_stats.csv`).
- With three times as many training tiles, or with 23 instead of 8 training plates, accuracy differs from the original set by at most one treatment.
- Per-plate intensity scaling barely changes the embeddings of the cell-specific models, and it does not significantly improve any of the four frozen models tested. Gain, offset and photon budget act on the expected image as a per-channel affine map. The per-tile standardisation of these models already removes such a map.
- Normalising against the DMSO control wells (pooled TVN) brings the frozen and fine-tuned models to similar NSC accuracy (97.1–98.1%). After this normalisation, fine-tuning gave no significant further gain on BBBC021.

NSC means that the nearest neighbour must be a different compound (103 treatments). NSCB means that it must also come from a different batch (92 treatments).

## Repository layout

```
cpvfm/                     library code
  data.py                  BBBC021 metadata (image ↔ MoA), percentile and per-plate scaling
  physics.py               image formation model, gain and noise estimation, re-imaging of tiles
  lora.py                  low-rank adapters on the qkv and proj projections, merging into the weights
  celldino.py              Cell-DINO backbones loaded into timm
  openphenom.py            OpenPhenom (Recursion) as a frozen backbone
  models.py                frozen timm backbones (ResNet-50, DINOv2, DINOv3)
  jump.py                  CPJUMP1 field access from the Cell Painting Gallery
  remote.py                single files from remote zip archives (HTTP range requests)

fetch_bbbc021.py           download only the 3,848 BBBC021 fields used
calibrate.py               per-plate background and DMSO level (inputs plate, plate_sqrt)
extract.py                 field embeddings for many model:mode:input configurations in one pass (GPU)
evaluate.py                well and treatment profiles, six normalisations, NSC / NSCB
compare.py                 exact McNemar test and bootstrap interval between two configurations
finetune_jump.py           LoRA fine-tuning of Cell-DINO CA on re-imaged JUMP tiles (main experiment)
finetune_jump_v2.py        same fine-tuning, varying the size and diversity of the training set
batch_leak.py, leak_probe.py   plate and batch prediction from DMSO embeddings (plate probe)
paper_stats.py             every paired test quoted in the manuscript → results/paper_stats.csv
make_figures.py, make_sample_figure.py   manuscript figures
check_data.py, check_jump_sample.py, exclude_shared_compounds.py   data checks

kaggle/                    builders of the Kaggle notebooks that produced the results
tests/                     CPU tests (evaluation logic, physics model, LoRA, Cell-DINO loading)
lean/                      Lean 4 proofs of the supplementary note (see lean/README.md)
results/                   per-treatment predictions and accuracy summaries (see below)
```

The scripts sit at the top level on purpose. The Kaggle notebooks copy them into one flat folder and call them as `python extract.py`, so this layout is exactly the code that produced the results.

## Results files

Every accuracy in the manuscript can be recomputed from the per-treatment predictions. Each `*_nsc_pred.csv` / `*_nscb_pred.csv` has one row per treatment (compound, concentration, true MoA, predicted MoA). `summary.csv` in the same folder lists the accuracies.

| Folder | Content | Manuscript |
|---|---|---|
| `results/eval_v2/` | frozen natural-image models (ResNet-50, DINOv2, DINOv3), colour and per channel | Table 5, Table S2 |
| `results/kaggle_step1/` | Cell-DINO, DINOv3 and OpenPhenom; models with per-plate scaling (`plate`, `plate_sqrt`); per-plate background and DMSO levels in `*/calib/calib.csv` | Tables 3 and 5, Table S2 |
| `results/kaggle_step2/{v2,s1,s2}/` | fine-tuning, three training runs: re-imaging (`eval_phys`) and standard augmentations (`eval_std`), with training histories | Table 1 |
| `results/kaggle_step3/{a,b,c}/` | size and diversity of the training set (`c` is the control with standard augmentations on the original set); `analyse_step3.py` writes `step3_summary.csv` and `step3_mcnemar.csv` | Table 2 |
| `results/leak_all_local.csv` | plate and batch probe of every Cell-DINO CA embedding, computed on one machine | Tables 2 and 4 (lower block) |
| `results/perplate_std_check.csv`, `results/nonlinear_probe_check.csv`, `results/thinning_correlation.json` | checks quoted in the text | Sections 2.7, 3.3, 3.4 |
| `results/paper_stats.csv` | paired tests quoted in the text | |
| `results/cluster_stats.csv` | the same comparisons at the level of compounds (sign-flip test, bootstrap over compounds) | Sections 2.6, 3.1, 3.4 |

Folder and file names follow the order in which the experiments were run. They map to the manuscript as follows.

| Name in files | Manuscript |
|---|---|
| `pct` · `plate` · `plate_sqrt` | percentile scaling · per-plate scaling · its square root |
| `rgb` · `perchannel` | colour input · each channel embedded separately |
| `none` · `dmso_z` · `tvn` | raw profiles · per-plate standardisation · per-plate TVN |
| `center` · `center_pooled` · `tvn_pooled` | mean subtraction · mean subtraction with pooled standard deviation · pooled TVN |
| `E0` · `E1` · `E2` · `E3` (step 3) | original set 8×96 fields · 8×192 · 8×288 · 23 plates × 100 fields |

## Reproducing

### 1. Environment

```bash
pip install -r requirements-lock.txt     # exact versions used for the reported numbers
python tests/test_physics.py              # image formation model and gain estimation on simulated images
```

`requirements.txt` gives minimum versions. Use `requirements-lock.txt` to reproduce the plate probe: with the same embeddings and code, the library versions of the Kaggle image gave plate accuracies 0.6 to 1.6 points higher.

### 2. From the released predictions (no images, no GPU)

Every accuracy and every paired test in the manuscript can be recomputed from the files in `results/`.

```bash
python paper_stats.py                              # all paired McNemar tests -> results/paper_stats.csv
python results/kaggle_step3/analyse_step3.py       # Table 2 -> step3_summary.csv, step3_mcnemar.csv
python overlap_tvn_finetune.py                     # Section 3.1: treatments corrected by fine-tuning and by pooled TVN
python exclude_shared_compounds.py                 # Section 3.1: without the 5 compounds shared with JUMP
python cluster_stats.py                            # Sections 2.6, 3.1, 3.4: every comparison repeated at the level of compounds
python compare.py A_nsc_pred.csv B_nsc_pred.csv    # exact McNemar test between any two configurations
```

| Manuscript | Source |
|---|---|
| Table 1 | `results/kaggle_step2/*/eval_*/summary.csv`, frozen model in `results/kaggle_step1/celldino/eval/` |
| Table 2 | `results/kaggle_step3/step3_summary.csv` |
| Table 3 | `results/kaggle_step1/{step1,celldino_plate,openphenom}/eval/summary.csv` (inputs `plate`, `plate_sqrt`) |
| Table 4 | `results/leak_all_local.csv` (lower block); upper block by `batch_leak.py` (needs embeddings) |
| Table 5, Fig. 4 | `results/eval_v2/summary.csv`, `results/kaggle_step1/*/eval/summary.csv` |
| Table S2 | the same summary files (all six normalisations) |
| p values in the text | `results/paper_stats.csv` |

### 3. From the embeddings (no GPU)

The field embeddings (`results/*/emb/*.npz`) are not in the repository because of their size. 37 of the 40 configurations (all except OpenPhenom, whose licence does not allow it) are on Zenodo, [doi:10.5281/zenodo.24653768](https://doi.org/10.5281/zenodo.24653768), under CC BY-NC 4.0. Unzip `CellPaint-VFM_embeddings.zip` and move the content of its `embeddings/` folder into the repository root, so that the files land in `results/`. The scripts below need these files and stop with a message if they are missing.

```bash
python batch_leak.py               # Table 4, upper block
python leak_all_local.py           # Tables 2 and 4, plate and batch probe of the fine-tuned models
python check_nonlinear_probe.py    # Section 3.3: non-linear classifiers and 200 principal components
python check_perplate_std.py       # Section 3.4: per-plate standard deviations from six DMSO wells
python make_figures.py             # Figs. 3 and 4 (add --vi for Vietnamese labels)
python evaluate.py results/kaggle_step1/celldino/emb/*.npz --out results/eval_check   # profiles and accuracies
```

### 4. Full pipeline (GPU)

The images, embeddings and fine-tuned models were produced on Kaggle with one T4 GPU per notebook.

1. Weights. Place the Cell-DINO files in `weights/cell_dino/` (or set `CELLDINO_DIR`): `channel_adaptive_dino_vitl16_pretrain_cells-ef7c17ff.pth`, `cell_dino_vitl16_pretrain_hpa_fov-3505c6c0.pth` and `cell_dino_vits8_pretrain_cp-37d20e9c.pth`. On Kaggle, attach them as a private dataset. DINOv3 needs a Hugging Face token with the DINOv3 licence accepted (Kaggle secret `HF_TOKEN`); DINOv2, ResNet-50 and OpenPhenom are downloaded automatically.
2. BBBC021. `python fetch_bbbc021.py --data <dir>` downloads only the 3,848 fields used, about 16 GB, by HTTP range requests into the plate archives. `python calibrate.py --help` lists the options of the script that computes the per-plate background and DMSO levels for per-plate scaling.
3. Frozen embeddings. `python kaggle/make_notebook.py` builds the extraction notebook (`extract.py` for all configurations, then `evaluate.py`).
4. Fine-tuning. `python kaggle/make_ablation_notebooks.py` builds the fine-tuning notebooks: `finetune_jump.py` for the three main runs (`--variant phys` and `--variant std`), and `finetune_jump_v2.py` for the size and diversity experiment. CPJUMP1 tiles are read from the Cell Painting Gallery through `cpvfm/jump.py`. Each run takes 25 to 38 minutes on a T4.
5. Upload a notebook, set Accelerator to GPU T4 and Internet to On, and run all cells. The notebooks write the `emb/`, `eval/` and `finetune/` folders found in `results/`.

`tests/smoke_finetune.py <dir>` checks LoRA, re-imaging and merging on the CPU and needs the Cell-DINO CA weights. `tests/test_evaluate_synthetic.py <dir>` checks the evaluation on the metadata written by `fetch_bbbc021.py`. `thinning_check.py` (Section 2.7) reads CPJUMP1 tiles over the network.

## Data and model weights

- **BBBC021v1** (Caie et al., *Mol. Cancer Ther.* 2010) is used as the test set, with MoA labels from Ljosa et al., *J. Biomol. Screen.* 2013. It is available from the [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/BBBC021).
- **CPJUMP1** (Chandrasekaran et al., *Nat. Methods* 2024) is used for training. It comes from the [Cell Painting Gallery](https://registry.opendata.aws/cellpainting-gallery/).
- **Weights are not included.** DINOv2, DINOv3 and ResNet-50 are loaded through [timm](https://github.com/huggingface/pytorch-image-models). Cell-DINO is released by Meta under the FAIR Noncommercial Research License and can be requested at <https://ai.meta.com/resources/models-and-libraries/cell-dino-downloads/>. OpenPhenom is released by Recursion on Hugging Face under a non-commercial licence. Those licences cover the weights, and any weights derived from them, including the fine-tuned model.

## Formal proofs

The supplementary note proves that intensity correction cannot add information (a Blackwell-type result). It also proves that a model invariant to a transformation cannot tell an image from its transformed version. These results are formalised in Lean 4 with Mathlib. All 17 results depend only on Lean's three standard axioms. See [`lean/README.md`](lean/README.md).

## License

The code in this repository is released under the [MIT License](LICENSE). The licence does not cover the data or the third-party model weights listed above.

## Citation

Ta, V. N. & Nguyen, T. H. M. Batch-effect correction for foundation-model cell profiling with an image formation model. *bioRxiv* (2026). https://doi.org/10.64898/2026.11.30.770129

```bibtex
@article{ta2026batch,
  title   = {Batch-effect correction for foundation-model cell profiling with an image formation model},
  author  = {Ta, Van Nhan and Nguyen, Thi Hong Minh},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.11.30.770129}
}
```

The BBBC021 embeddings are cited separately as doi:10.5281/zenodo.24653768.
