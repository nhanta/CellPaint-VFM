# CellPaint-VFM

**Batch-effect correction for foundation-model cell profiling with an image formation model**

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
[![Lean 4](https://img.shields.io/badge/proofs-Lean%204%20%2B%20Mathlib-purple.svg)](lean/README.md)

Code, per-treatment predictions and machine-checked proofs for the manuscript of the same title.

Cells treated identically but imaged on two different plates can receive different profiles. This is a *batch effect*. We model how a fluorescence image is formed, with Poisson photon counting, a plate-dependent photon budget, gain, offset, read noise, blur and crosstalk. The model is used to re-image [JUMP Cell Painting](https://jump-cellpainting.broadinstitute.org/) fields as if they had been recorded on other plates. The channel-adaptive Cell-DINO model is then fine-tuned with low-rank adapters (LoRA), so that a re-imaged tile keeps an embedding close to that of the recorded tile. Everything is evaluated by mechanism-of-action (MoA) retrieval on **BBBC021**, which is never used for training.

<p align="center">
  <img src="assets/fig_method.png" alt="Method overview: image formation model, fine-tuning with re-imaged JUMP tiles, model architecture with LoRA, and evaluation on BBBC021" width="100%">
</p>

*Figure 2 of the manuscript.* (a) The image formation model. Solid boxes are parameters that act as an affine map on the expected image. (b) Fine-tuning on JUMP. A frozen reference model embeds the recorded tile, and the model with LoRA embeds the same tile re-imaged with (a). (c) Architecture of Cell-DINO CA with LoRA on the attention projections. (d) Evaluation on BBBC021, with the three corrections (1)–(3) shown in green.

## Main results

MoA accuracy (percent) of the Channel-Adaptive Cell-DINO model on BBBC021. Fine-tuned values are means over three training runs.

| Model | Raw NSC | Raw NSCB | Pooled TVN NSC | Pooled TVN NSCB | Plate probe ↓ |
|---|---:|---:|---:|---:|---:|
| Frozen | 81.6 | 67.4 | 97.1 | 92.4 | 63.5 |
| Fine-tuned, standard augmentations | 83.5 | 69.9 | 98.1 | 94.2 | 60.5 |
| **Fine-tuned, re-imaging** | **90.6** | **72.8** | 98.1 | 94.6 | **58.7** |

- With raw profiles, fine-tuning with re-imaging raises NSC accuracy from 81.6% to 90.6%. It beats fine-tuning with standard augmentations in all three runs (exact McNemar test, p ≤ 0.016). The DMSO embeddings also carry less plate information (plate probe; chance level 1.8%).
- The gain holds with three times as many training tiles, and with 23 instead of 8 training plates.
- Per-plate intensity scaling barely changes the embeddings of the cell-specific models, and it does not significantly improve any of the four frozen models tested. Gain, offset and photon budget act on the expected image as a per-channel affine map. The per-tile standardisation of these models already removes such a map.
- Normalising against the DMSO control wells (pooled TVN) brings the frozen and fine-tuned models to similar NSC accuracy (97.1–98.1%). Fine-tuning therefore helps mainly when no control wells are available.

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
| `results/eval_v2/` | frozen natural-image models (ResNet-50, DINOv2, DINOv3), colour and per channel | Tables 2–4 |
| `results/kaggle_step1/` | Cell-DINO and OpenPhenom; all models with per-plate scaling (`plate`, `plate_sqrt`); per-plate background and DMSO levels in `*/calib/calib.csv` | Tables 2–5 |
| `results/kaggle_step2/{v2,s1,s2}/` | fine-tuning, three training runs: re-imaging (`eval_phys`) and standard augmentations (`eval_std`), with training histories | Table 6, upper block |
| `results/kaggle_step3/` | size and diversity of the training set; `analyse_step3.py` writes `step3_summary.csv` and `step3_mcnemar.csv` | Table 6, lower block |
| `results/paper_stats.csv` | paired tests quoted in the text | |

Folder and file names follow the order in which the experiments were run. They map to the manuscript as follows.

| Name in files | Manuscript |
|---|---|
| `pct` · `plate` · `plate_sqrt` | percentile scaling · per-plate scaling · its square root |
| `rgb` · `perchannel` | colour input · each channel embedded separately |
| `none` · `dmso_z` · `tvn` | raw profiles · per-plate standardisation · per-plate TVN |
| `center` · `center_pooled` · `tvn_pooled` | DMSO centring · centring + pooled scaling · pooled TVN |
| `E0` · `E1` · `E2` · `E3` (step 3) | original set 8×96 fields · 8×192 · 8×288 · 23 plates × 100 fields |

## Reproducing

```bash
pip install -r requirements.txt
python tests/test_physics.py                                   # image formation model
python tests/smoke_finetune.py /tmp/smoke                       # LoRA, re-imaging, merge (CPU)
python tests/test_evaluate_synthetic.py <folder with BBBC021 CSVs>
```

Recompute the statistics from the released predictions (no images needed):

```bash
python compare.py A_nsc_pred.csv B_nsc_pred.csv    # exact McNemar between two configurations
python paper_stats.py                              # all paired tests of the manuscript
python results/kaggle_step3/analyse_step3.py       # training-set size and diversity
```

The full pipeline was run on Kaggle with one T4 GPU. `python kaggle/make_notebook.py` builds the BBBC021 extraction notebook, and `python kaggle/make_ablation_notebooks.py` builds the fine-tuning notebooks. Upload a notebook, set Accelerator to GPU T4 and Internet to On, then run all cells. The extraction notebook fetches only the fields it needs, about 16 GB, through HTTP range requests into the plate archives.

## Data and model weights

- **BBBC021v1** (Caie et al., *Mol. Cancer Ther.* 2010) is used as the test set, with MoA labels from Ljosa et al., *J. Biomol. Screen.* 2013. It is available from the [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/BBBC021).
- **CPJUMP1** (Chandrasekaran et al., *Nat. Methods* 2024) is used for training. It comes from the [Cell Painting Gallery](https://registry.opendata.aws/cellpainting-gallery/).
- **Weights are not included.** DINOv2, DINOv3 and ResNet-50 are loaded through [timm](https://github.com/huggingface/pytorch-image-models). Cell-DINO is released by Meta under the FAIR Noncommercial Research License. OpenPhenom is released by Recursion on Hugging Face under a non-commercial licence. Those licences cover the weights, and any weights derived from them, including the fine-tuned model.

## Formal proofs

The supplementary note proves that intensity correction cannot add information (a Blackwell-type result). It also proves that a model invariant to a transformation cannot tell an image from its transformed version. These results are formalised in Lean 4 with Mathlib. All 17 results depend only on Lean's three standard axioms. See [`lean/README.md`](lean/README.md).

## License

The code in this repository is released under the [MIT License](LICENSE). The licence does not cover the data or the third-party model weights listed above.

## Citation

The preprint reference will be added here when it is posted.
