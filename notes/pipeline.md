# Pipeline (living document)

## What the pipeline does, at a high level
Input: a trained transformer and a finite input domain. Output: a short D-RASP program plus a report of how faithful
it is. Steps (current state; ✅ built, ◐ partial, ☐ not built):
1. ✅ **Load / convert the model** into the decompiler's GPT-2 format, exactly (InterpBench via `convert.py`, verified
   to 1e-5 relative error; the paper's and GPT-2's own models load natively).
2. ✅ **Exact rewrite** into a (very long) D-RASP program — the decompiler's own first step, exact when there is no
   LayerNorm; ◐ with LayerNorm, each LayerNorm is either linearised or kept "frozen" after an exhaustive check (D6).
3. ✅ **Prune** with the decompiler's causal mask learning (coefficient sweep over three stages; local driver, D5/D7),
   producing a small subgraph that reproduces the model's answers on >= 90% of inputs.
4. ✅ **Name the parts** (primitive matching → readable D-RASP code; the decompiler's post-processing).
5. ✅ **Check behaviour on every input** (`enumerate_check.py`, G1) where the domain is enumerable.
6. ◐ **Check structure by interventions**: fast exact single-swap relevance of every head with tolerance δ
   (`relevance.py`, D1-D4) → which heads the model actually depends on (E*_1(δ)). Built at head level for no-LN models.
7. ☐ **Repair / construct the program from the relevance check** (add missing relevant parts, drop irrelevant ones;
   show redundancy explicitly) — the core of our method, not built yet.
8. ◐ **Intervention-consistency test**: perturb the program and the real network the same way and measure agreement
   (G2/G3). Level A (head sets in the network, E010/E011) and level B v1 (the decompiler's actual pruned program, E012)
   built; level B v2 (named primitives) pending.
Original decompiler = steps 1-4 (with its own 90% behavioural check). Our method adds 2◐, 5, 6, 7, 8.

# Pipeline decisions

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
*Refined 2026-11-30 (E012/E013):* consistency is required per program line under an explicit, path-aware alignment τ
(each variable ↔ the path set the network actually uses, found by path-level swaps); see `investigations.md`,
"GOAL — restated 2026-11-30".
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
*Goal addendum (2026-11-30):* programs must be self-contained; frozen scales are a reported fallback only. Target:
replace each frozen LayerNorm by a readable `norm_scale(v)` table keyed on a program-computed variable (E015).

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

## Intervention consistency
**D13. Run the intervention test on the program itself, inside the construction loop, and choose repairs by it.**
A head flagged by single-swap relevance as "in the program but irrelevant to the network" can need opposite repairs:
remove it (it leaks a signal the network's head does not carry) or add its backups (it is one of several redundant
routes). *Why:* E012 — count of 'a': removing the flagged heads raises agreement 99.2→99.99% and worst-swap 93.6→99.98%;
dedupe: removing the flagged head drops agreement 98.3→11.5%, while adding its backups (L1H0, L1H2) gives full
consistency (E011). Reviewer question on spurious dependence.

## Path-level relevance
**D14. Path relevance is anchored on relevant nodes** (`src/ibdecomp/path_relevance.py`, `run(anchored=True)`):
input paths are tested only for heads / MLPs whose whole-output swap is relevant at δ, plus the unembedding.
Edges into inert nodes that matter only under input-path swaps are reported as a diagnostic, not required.
*Why:* E014, case 24 — swapping MLP0's contribution into L1H2's key input changes 77% of answers, while swapping L1H2's
whole output (a real donor output) changes 0.2%: input-path swaps can push an inert head into states no real input
produces (the path-patching off-manifold problem; same family as the dormant pathway in E006). Requiring them would
force programs to model off-manifold behaviour of heads that never matter on real inputs. Consistent with D0
(structure required at the single-swap level of real values). Reviewer question Q30.
*Revised (E014b, 2026-11-30):* "whole-output swap irrelevant" mixes two cases. **Inert** nodes (case 24: L1H1-L1H3,
joint swap of all three 0.0%) stay excluded. **Redundant** nodes (19n: L1H0, L1H1 each 0%, jointly 49.9%) are backups
and must be kept, shown as alternatives. Rule: individually irrelevant nodes with relevant path evidence are swapped
jointly; if the joint swap is relevant, minimal backup groups are found (`PathRelevance.backup_groups`) and their members
anchor path search like relevant nodes.

## Readability
**D15. Context-free lines (Nathan, 2026-11-30).** Every program line must be a fixed function of the inputs it declares;
nothing (in particular position or a normalisation scale) may change a line's meaning unless it is a declared input of
that line. Consequences: no `norm(...)` lines with implicit effects and no hidden position-dependent scales. A LayerNorm
that cannot be linearised is absorbed into the tables of the lines that read it, declaring the variables its scale depends
on (in D-RASP every variable is categorical, so the scale is a fixed function of the variables present at a position).
The cost shows up as table size, which is reported. *Why:* E015-E015d (`norm` reached 0.99 self-contained but makes
every downstream contribution depend on undeclared context). Reviewer question Q31.

**D16. LayerNorm policy (2026-11-30, after E015-E015g).** Per LayerNorm, use the cheapest context-free form that passes
the tolerance on an exhaustive (or, for large domains, sampled) check, fitted in forward order through the program:
1. a constant (the original decompiler's linear LayerNorm);
2. a small table over declared inputs;
3. the exact table over the variables present.

Report each LayerNorm's form and cost. Evidence:
- constants suffice for 5 of the 6 exhaustively checked paper models ((aa)*, Tomita 1/2, Tomita 7 [pending exhaustive],
  (abab)* on training lengths);
- InterpBench models have no LayerNorm;
- (aaaa)* is the exception: 3 of its 5 LayerNorms are constants, but L1.ln_1 needs the full (count × position) table and
  no small form was found (E015f/g). It is reported as "LayerNorm is part of the algorithm".

GPT-2 (R2): all 25 LayerNorms constant gives 0% agreement. 2-cell start-token scales on all 25 give 93.6%,
self-contained and context-free, so rung 2 with 2 cells is the default for GPT-2.
