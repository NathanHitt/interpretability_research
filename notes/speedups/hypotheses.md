# Speedup hypotheses (S-series)

## SH1 — Gradient attribution ranks edges well enough to ORDER exact checks, but not to certify them
Edge attribution scores (EAP: clean-input gradient · activation difference) correlate positively with exact
single-swap relevance on our models, and every exactly-relevant edge scores above every exactly-irrelevant one
(perfect separation), OR some relevant edges score low (false negatives). Literature: R² = 0.27 on a 4-layer
attention-only model (Syed et al. 2023); failure modes: attention saturation, LayerNorm, cancellation.
Prediction: positive rank correlation, imperfect separation → attribution usable for ordering only.
**Status:** SUPPORTED (S1): Pearson 0.56-1.00 (dominated by 1-2 big heads) but Spearman -0.10..0.95, weak on deep
models; perfect separation on only 4/8 models (failures up to 8 heads). Use for ordering, never for certification.

## SH2 — Exact single-swap relevance can be computed much faster with identical verdicts
Caching upstream activations and recomputing only downstream layers, batching all swaps, and stopping at the first
answer flip for relevant edges reproduces the naive exhaustive verdicts exactly, at a large wall-clock reduction.
Prediction: identical relevant/irrelevant sets; >= 3x speedup (more for deeper heads).
**Status:** SUPPORTED (S2): identical verdicts on 8/8 models; 1.2-25x faster (>= 3x on 6/8).

## SH3 — A target-sparsity schedule traces the pruning frontier with far fewer runs
Replacing the sparsity-penalty sweep with one run whose target edge count is lowered over training (Edge Pruning /
CoFi Lagrangian), checkpointing configs along the way, reaches the same sparsest program at >= 90% match as the
~4-16-run stage-1 sweep, in ~1-2 run-equivalents.
Prediction: comparable fewest-edges-at-0.9 (within ~20%), >= 3x fewer run-equivalents; risk: path dependence.
**Status:** partially supported (S3). 2-17x less wall-clock (1-2 run-equivalents vs 4-16 runs); equal or sparser on 4/6
models (ib24 4 vs 12, ib24pa 4 vs 12, ib13 11 vs 11, ib7 11 vs 25 with geometric ramp), worse on ib14 (35 vs 17) and
ib103 (10 vs 6). Strong path dependence: accuracy can collapse mid-ramp; result depends on ramp shape.
