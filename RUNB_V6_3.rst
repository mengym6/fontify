Run B v6.3: region-specific directional pixel reconstruction
===========================================================

Base: v6.2 plus the complete TensorBoard cards (69dd717d).
All pixel objectives retain their existing Smooth L1 beta=0.01, RGB scale,
valid support and reduction denominators. No foreground/background
renormalization, extra copy of a local pixel, or new region is introduced.

* F2 global RGB: excess ink 1.5, missing ink 1.
* F2 local GEN extra-stroke support: excess ink 1.5, missing ink 1.
* F2 local GT missing-stroke support: missing ink 1.5, excess ink 1.
* Remaining local BF support and every F1 pixel objective: 1:1.

``bf_extra`` is the frozen teacher's GEN extras union. ``bf_missing`` is the
GT union of entire missing BF stages and the v6.1 residual missing fragments
(after removing matched GEN coverage mapped back to GT). Both are detached,
intersected with the unchanged BF supervision union, validity and BF label.
The teacher, J regions and matching algorithm remain unchanged.

``BF_OVERLAP_POLICY`` selects how overlapping defect masks are handled:
``independent`` raises each direction once, ``extra`` gives the extra-stroke
mask priority, and ``missing`` gives the missing-stroke mask priority.
The selected policy is bound to calibration metadata and saved hparams.
No weight is multiplied twice and the original union denominator is retained.

Run ``bash finetune_stroke_regions_v6_3.sh`` with the intended overlap policy.
The launcher sets BF_EXTRA_INK_WEIGHT=1 (disabling v6.2's uniform local bias),
BF_DEFECT_INK_WEIGHT=1.5 and F2_EXTRA_INK_WEIGHT=1.5. Older launchers keep their
original defaults. The other training settings, warm-up checkpoint and outer
weights are kept from v6. New protocol gradients are measured without
refitting those coefficients. Training remains 51 epochs: F1 only for 30,
then both forwards for 21. Quality metrics and S remain unweighted.

TensorBoard preserves full input/reconstruction/Stroke cards for all epochs.
R_global_extra/missing are raw directional global terms. R_BF_extra/missing
are raw local terms. R_BF_extra_boost/missing_boost record only the additional
local contributions, allowing R_BF to be reconciled with its components.
