# OpenPhenom: predictions written before the run (2026-11-19)

Written before any OpenPhenom embedding was computed. The run is Kaggle kernel
`anselmjohn/cpvfm-step1e-openphenom` (configs openphenom:native:{pct,plate,plate_sqrt}, tile 256, size 256).

## Basis

The released preprocessing (huggingface_mae.py, `MAEModel.predict`) is: uint8 -> /255 -> `nn.InstanceNorm2d(affine=False)`.
That means every image and every channel is standardised by its own mean and standard deviation, as in
Cell-DINO. Percentile scaling and the per-plate scaling (I-b)/k differ by a positive affine map of each
channel of a field (Sec. 2.5 of the paper). So OpenPhenom should see the same input under both, apart
from clipping and uint8 quantisation. With headroom 2, plate-scaled values use about half of the 0-255
range, so quantisation is coarser and the match is not exact.

## Predictions

1. **Embeddings.** The median cosine similarity between the plate-scaled and percentile-scaled embeddings of the same field is at least 0.99. This is the same order as Cell-DINO (0.999).
2. **Accuracy.** Plate scaling vs percentile scaling shows no significant McNemar difference (p >= 0.05) under NSC and NSCB, both raw and with pooled TVN.
3. **Square root.** The square root is not affine, so it changes the embeddings: the median cosine similarity to percentile is clearly below that of plate scaling. The theory gives no direction for the accuracy change. Theorem 1 only says it cannot add information.
4. **Batch information.** Plate scaling does not reduce the plate or batch accuracy of the DMSO linear probe (batch_leak.py) by more than a few points compared with percentile scaling.
5. **Pooled TVN** raises NSCB accuracy, as the model card itself recommends TVN. This is a recommendation of the authors, not a prediction of our theory.

Predictions 1, 2 and 4 follow from the affine argument plus instance normalisation. If prediction 1 fails, the affine argument is wrong for this model, or the preprocessing differs from the released code.

## Outcome (added after the run, 2026-11-19; kernel anselmjohn/cpvfm-step1e-openphenom v1)

1. Held: median cosine similarity between plate and pct embeddings was 0.9995 (5th percentile 0.997); random pairs gave 0.892.
2. Held: plate vs pct gave NSC 4 vs 2 (p=0.69) and NSCB 2 vs 1 (p=1.0) raw; with pooled TVN, NSC 3 vs 4 (p=1.0) and NSCB 3 vs 0 (p=0.25).
3. Held: the square-root median cosine similarity was 0.858. After pooled TVN, NSCB fell from 76.1 to 66.3 (2 vs 11, p=0.022; first written as 0.023, corrected 2026-11-20 after recomputing the exact McNemar p = 0.02246).
4. Held: plate accuracy was 50.1 for pct and 51.2 for plate (54.1 for sqrt). Batch accuracy was 82.6, 84.1 and 81.6.
5. Held: pooled TVN raised NSCB from 52.2 to 76.1 (23 vs 1, p<0.001).

Accuracy was low overall: raw 60.2/52.2 and pooled TVN 85.4/76.1, below DINOv2-B per channel (p<=0.021).
