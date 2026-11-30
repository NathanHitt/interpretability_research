# Speedup experiment log (S-series; append-only)

Context: attempt to speed up decompilation (see README.md). Machine: 8-core Mac CPU, shared with main-project runs
(E007 tomita7/aastar on 4 workers; E009 selective-LN validation on 2 threads) — wall-clock numbers are approximate.

---

## S3 — Target-sparsity schedule for stage-1 pruning (2026-11-30)
**Question (SH3):** can one stage-1 run with a moving target edge count (Edge Pruning / CoFi Lagrangian) recover the
stage-1 frontier that the coefficient sweep (4-16 runs) produced, at much lower cost?
**Implementation** (decompiler worktree, branch selective-ln, commits 0ed232c, dc45310; module
`crasp/scripts/patching/target_schedule.py`, opt-in config key `target_schedule`; absent → upstream behaviour):
loss term lam1·(t−s) + lam2·(t−s)², s = Σσ(θ) expected kept edges, t lowered from E to end_frac·E over
ramp_steps (linear or geometric), lam by gradient ascent (SGD maximize, lr 1e-3); fixed total_steps, no early stop;
at K checkpoints the current program is tested (100 test batches × 120) under two binarisations: upstream θ>0 and
top-k (k = round(t), Edge Pruning-style), both followed by dangling-edge removal.
**Setup:** IB_DECOMPILER=ours, stage 1 only, settings as E002/E004 (split_mlps False, linear_LN False, lr_LN_var 0);
3000 steps, ramp 2400, K=10 (linear) / 14 (geometric), seed 0; end_frac below the sweep's sparsest ≥0.9 result
(0.03; 0.01 ib103; 0.05 ib14; 0.08 ib7). Configs/outputs `runs/S3/<model>_{s0,geo}/`; analysis `runs/S3/analyze.py`.
Times = true run time (args.json → output.json), so the sweep total excludes queue waits; all runs shared the CPU with
other jobs (approximate).
Smoke test finding: with a gradual target, upstream θ>0 binarisation can give 0 edges while ~48 are expected (mask mass
spread just below 0) → top-k binarisation recorded too.

| model | sweep: runs / time / fewest edges @≥0.9 | linear: time / fewest | geometric: time / fewest | time saved (both runs) |
|---|---|---|---|---|
| ib24 | 4 / 1,788 s / 12 | 779 s / **4** | — | 2.3x |
| ib24pa | 4 / 1,252 s / 12 | 426 s / **4** | — | 2.9x |
| ib13 | 16 / 3,721 s / 11 | 673 s / **11** | — | 5.5x |
| ib103 | 16 / 8,325 s / 6 | 1,137 s / 15 | 781 s / 10 (0.992) | 4.3x |
| ib14 | 16 / 5,260 s / 17 | 352 s / 35 | 303 s / 65 | 8.0x |
| ib7 | 16 / 13,773 s / 25 (0.985) | 421 s / 38 (0.954) | 392 s / **11** (0.919) | 16.9x |

Heads at the best point: ib24/ib24pa schedule keeps only L0H0 (sweep's 12-edge point also kept L0H3; pa's planted
position head is still dropped, so the schedule does not change Result 2); ib13 identical heads; ib103 linear keeps
L0H0+L2H0, geometric top-k keeps L2H0 only (as sweep); ib7 geometric keeps only L0H0 (the GT head; sweep kept 3 heads).
**Dynamics:** linear ramp loses the sparse region where it moves fastest (ib103 checkpoints jump 33 → 3 edges); geometric
ramp front-loads large drops, and accuracy can collapse mid-ramp and partly recover in the hold phase (ib14 at 0.0 for
>1,000 steps; ib7 0.03 → 0.92). Strong path dependence; a second seed was not run (CPU budget).
**Conclusion (SH3 partially supported):** 2-17x less wall-clock than the sweep in 1-2 run-equivalents per model; equal or
sparser programs on 4/6 models (ib24, ib24pa, ib13 with linear; ib7 with geometric), clearly worse on ib14 and somewhat
worse on ib103. Not a drop-in replacement: quality depends on ramp shape and is unstable mid-run. Promising variants:
slower final descent (hold at each checkpoint before testing), restarts from the best checkpoint, or using the schedule
to locate the sparse region and then 1-2 fixed-coefficient runs there.

---

## S1 + S2 — Attribution vs exact relevance; fast exact relevance (2026-11-30)
`scripts/s1s2_relevance.py` on 8 InterpBench models (head-level single-swap relevance, 5 donor permutations; exhaustive
for 24, 13, 14, 7, 24pa50, else 20k sampled inputs). Results: `results/S1S2_<model>.json`. CPU shared (approximate times).
| model | heads | relevant (any flip) | naive exact | fast exact | speedup | verdicts identical | attribution time | Spearman | Pearson | perfect separation | relevant heads scoring <= an irrelevant one |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 8 | 3 | 41.8 s | 11.3 s | 3.7x | yes | 3.7 s | 0.63 | 0.99 | no | 1 |
| 24pa50 | 8 | 2 | 103.8 s | 42.1 s | 2.5x | yes | 13.2 s | 0.76 | 0.97 | yes | 0 |
| 13 | 8 | 2 | 104.3 s | 35.6 s | 2.9x | yes | 12.1 s | 0.76 | 0.97 | yes | 0 |
| 14 | 8 | 3 | 27.2 s | 22.6 s | 1.2x | yes | 7.5 s | 0.87 | 1.00 | yes | 0 |
| 7 | 8 | 8 | 97.5 s | 4.3 s | 22.9x | yes | 11.8 s | 0.95 | 1.00 | n/a (all relevant) | 0 |
| 19 | 8 | 2 | 136.3 s | 42.0 s | 3.2x | yes | 10.0 s | 0.22 | 0.56 | no | 1 |
| 103 | 12 | 9 | 226.8 s | 9.1 s | 25.0x | yes | 9.6 s | 0.05 | 0.99 | no | 8 |
| 2 | 16 | 14 | 248.3 s | 19.9 s | 12.5x | yes | 12.7 s | -0.10 | 1.00 | no | 8 |
**S2 (SH2):** fast exact relevance gave IDENTICAL verdicts on all 8 models, 1.2-25x faster (largest when many heads
are relevant — early exit — or deep, where downstream-only recompute saves most). SH2 supported (speedup >= 3x on
6/8; smallest on case 14 where few heads are relevant and most need the full sweep).
**S1 (SH1):** attribution is cheap (one backward per input batch) and its Pearson correlation is high because one or
two dominant heads drive it, but its RANK correlation is weak on deeper models (103: 0.05, 2: -0.10) and separation of
relevant from irrelevant heads fails on 4/8 models (up to 8 relevant heads scoring at or below an irrelevant one).
Many of those are the "barely relevant" heads that flip 0.02-0.4% of inputs (see main-project relevance tolerance).
SH1 supported: usable to ORDER exact checks, not to certify irrelevance — matches the literature (R² 0.27, Syed et al.).

## Adoption (2026-11-30)
S2 adopted as `src/ibdecomp/relevance.py` (re-validated: zero mismatches vs S2 reference on cases 24, 2), with
attribution ordering (S1) and the δ tolerance; S3 schedule kept optional. Rationale: `../pipeline.md` D1-D5.
