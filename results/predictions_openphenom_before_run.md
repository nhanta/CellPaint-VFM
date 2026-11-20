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
