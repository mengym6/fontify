Run B v6.2: directional local BF reconstruction
================================================

Base: v6.1, 0e126de2c909d7c86306667a0b0047582666c97f.
Only F2 local BF Smooth L1 changes: darker-than-GT channel errors receive
weight 1.5 and lighter-than-GT errors retain weight 1. Both use the original
BF union area, RGB mean, per-glyph reduction and Smooth L1 beta=0.01.
The normalized RGB sign is preserved by the positive channel scales.
At weight 1 the original values and gradients are recovered exactly.

Run ``bash finetune_stroke_regions_v6_2.sh`` after validating the new loss
identity. ``BF_EXTRA_INK_WEIGHT`` defaults to 1.5; older launchers default to 1.
F1, F2 global RGB, Edge, VGG, J, H, architecture, reviewed dataset and the
30-epoch F1-only stage are unchanged. Training starts from the same validated
RGB ep14/head warm-up, for 51 epochs. Keep the prior outer coefficients fixed
for this controlled loss change and measure their gradients under the new
protocol; do not present that measurement as newly fitted coefficients.

TensorBoard adds unweighted ``R_BF_extra`` and ``R_BF_missing``. ``R_BF`` is
1.5 times the former plus the latter. Existing quality metrics and S keep
their original definitions. v6 and v6.2 also differ by the v6.1 mask fix;
their comparison alone does not isolate the directional weighting effect.
