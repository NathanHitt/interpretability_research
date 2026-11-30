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
