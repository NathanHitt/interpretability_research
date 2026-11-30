# Pipeline decisions (living document)

Each decision states what the pipeline now does, why, and the experiment(s) it rests on. Experiment IDs: main project
E-series in `experiment_log.md`; speedups S-series in `speedups/experiment_log.md`; compute C-series in
`compute/experiment_log.md`; real model R-series in `realmodel/experiment_log.md`. Code baseline: tag
`v0-original-decompiler` (unmodified decompiler); our decompiler changes live on branch `selective-ln` of
`external/decompiling_transformers_ours` (select with `IB_DECOMPILER=ours`).

## Objective
**D0. What a decompiled program must satisfy.** G1-G4 (same answers; same response to interventions on program
variables; nothing outside the program matters; nothing useless), with structure required at the single-swap level,
>= 90% agreement tolerance with actual worst-case/mean numbers reported, joint interventions sampled and reported.
Statistical guarantees for non-enumerable domains are deferred until the method exists.
*Why:* E004/E006 (sufficiency-based programs mispredict interventions under redundancy); exactness under all
intervention combinations is exponential and pulls in dormant pathways (E006: L0H3). Details: `investigations.md`
("Formal target", "Operational target", "Relevance tolerance"); reviewer questions Q20, Q21.

## Relevance checking
**D1. Relevance is decided by exact interchange interventions, never by attribution alone.**
*Why:* S1 — attribution ranks the dominant heads well (Pearson 0.56-1.00) but its rank correlation is weak on deeper
models (Spearman 0.05 and -0.10 on cases 103 and 2), and on 4/8 models up to 8 relevant heads score at or below an
irrelevant one. Matches the literature (EAP vs exact R² = 0.27, Syed et al. 2023; `lit_speedups/patching_checks.md`).

**D2. Use the fast exact relevance checker** (`src/ibdecomp/relevance.py`): cached clean activations, recompute only
from the swapped layer onward, batched, early exit once the verdict is decided.
*Why:* S2 — identical verdicts to full recomputation on 8/8 models, 1.2-25x faster. Re-validated in the module
(zero mismatches vs the S2 reference on cases 24 and 2).

**D3. Relevance tolerance δ = 1% by default:** a head is relevant iff its swap changes the answer on more than δ of
(input, donor) pairs; every head's effect size is reported, and the joint effect of everything excluded must stay
within the global tolerance.
*Why:* S1/S2 case 2 — with "any flip", 14/16 heads count as relevant, 13 of them at 0.02-0.4%. Effect of δ = 1%:
case 2 relevant heads 14 → 1 (the fetch head L3H0), case 24 3 → 1 (L0H0). Cost: heads can only be declared
irrelevant after a full sweep (case 2: 145 s vs 30 s at δ = 0). Reviewer question Q26.

**D4. Order exact checks by attribution score.** Cheap (one backward pass per batch); confirms relevant heads early;
never changes a verdict. *Why:* S1 (good for ordering), S2 (early exit gains most when relevant heads come first).

## Pruning (sparsity search)
**D5. Keep the coefficient sweep as the default; the target-sparsity schedule is available but not default**
(config key `target_schedule`, branch `selective-ln`).
*Why:* S3 — the schedule is 2-17x cheaper and equal or sparser on 4/6 models, but clearly worse on 2 (case 14: 35 vs
17 edges; case 103: 10 vs 6) and unstable (accuracy collapsed mid-run on two models). Next: a stabilised variant
(hold at each target, restart from best checkpoint, or schedule-then-short-sweep).

**D6. Selective LayerNorm linearisation** (config key `ln_modes`): linearise a LayerNorm only if an exhaustive
one-at-a-time check shows it changes no answers; otherwise keep its true per-input scale ("frozen").
*Why:* E008 (linearisation harmless for (aa)*, one culprit LayerNorm in (aaaa)*), E009 (aaaastar 0.678 → 0.999 with
nothing pruned). Caveat: frozen scales come from the full network (program exact but not self-contained there).

**D7. Earlier deviations from the original search, kept:** local thread-pool driver instead of HTCondor; KL early-stop
floor 1.0; frontier filter `acc > baseline or acc >= 0.9`; split_mlps False for InterpBench; dense-parent cap
(skip frontier parents with > max(60, 4 x sparsest good) edges); resume from completed runs.
*Why:* E001b, E002 log entries (11:50, 14:35, 20:26), E007.

## Compute
**D8. Pruning runs on CPU, one thread per job.** *Why:* C1b — the Apple GPU (MPS) is 8.9x SLOWER for a real pruning run
on a small model (hook and synchronisation overhead), although plain passes are 2-7x faster (C1).
**D9. Use the Apple GPU for large plain forward workloads** (GPT-2 / R-experiments, big exhaustive checks):
`head_relevance(..., device="mps")`, `bench_mps.py` numbers in C1. *Why:* C1.
**D10. The device is part of the experimental setup and is recorded.** *Why:* C1b — CPU and MPS runs of the same job
landed on different programs (12 vs 4 edges).
**D11. Job cap available, not yet default:** `IB_MAX_JOBS=N` makes every pruning job take one of N lock-file slots
(`src/ibdecomp/slots.py`). *Why:* oversubscription (~20 processes on 8 cores) observed; benefit untested (C2 pending).

## Checking programs
**D12. Re-check reported programs independently on every input where feasible** (`scripts/enumerate_check.py`).
*Why:* E007 — the original pipeline copies stale accuracy for empty graphs (Tomita 1: reported 1.0, actual stage-3
model 0%); exhaustive checks caught it. Reviewer question Q25.
