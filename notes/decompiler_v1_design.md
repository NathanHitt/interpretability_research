# Path-aware decompiler, version 1 — design (2026-12-01)

Theory and motivation: `faithful_decompilation_design.md` (ICCD: unique relevant set E*, alignment, redundancy). This
document is the build plan. It is grounded in the experiments since then (E010-E016, P-series, R-series), and its
acceptance criteria are the consolidated goal in `investigations.md` ("GOAL — consolidated 2026-12-01").

## 1. Goal of v1
Given a converted model and a finite domain, output:
- (a) a readable, self-contained D-RASP program;
- (b) an alignment: each line → the network path(s) it stands for;
- (c) a certificate: every acceptance test with its numbers and bounds, plus the program size.

The structure comes from what the network uses (swap relevance), not from sufficiency-driven pruning. The original
decompiler's back end (fitted constants, MLP conversion, primitive matching, code generation) is reused.

## 2. Why each step exists (failure → fix)
| failure of the original decompiler | evidence | v1 step that fixes it |
|---|---|---|
| spurious lines (leak) | Result 5, count: L0H3 / L1H3; removing them → 0.9999 | structure = relevant paths only (S2); repair rule R2 |
| hidden backups | dedupe L1H0 / L1H1 group; swap-neighbours MLP0 / MLP1 pair | backup groups from joint swaps (S1); members kept (S2) |
| wrong carrier | Result 6: 17/38 lines; reverse / swap use MLP copies | each line *is* a relevant path (S2); repair rule R3 |
| missing route | first occurrence: MLP0 route (E014; E016-E a1 = b; E016-G delete a1) | relevant paths include MLP routes (S1); repair rule R1 |
| LayerNorm | constants fine for 5/6 paper models; GPT-2 needs 2-cell scales; aaaastar algorithmic | D16 policy (S0) |
| numeric matrices | P4: library gaps; P4b: reverse fully named | primitive matching with stage-1b library (S4) |

## 3. Pipeline
**S0 Setup.** Exact conversion (`convert.py` / R2 wrapper); domain; LayerNorm forms per D16: constant → 2-cell
start-token table → exact table, each checked; no frozen scales in the output.

**S1 Relevance** (`src/ibdecomp/path_relevance.py`, E014).
- Node relevance by whole-output swaps.
- Joint swaps of the individually irrelevant nodes that have path evidence: inert (excluded) vs backup groups (kept).
- Anchored path relevance for every consumer (q, k, v, MLP input, lm_head).
- Output: relevant paths per consumer, backup groups, effect sizes.

**S2 Structure.** Write the decompiler config (`{layer: {"v": {h: [paths]}, "qk": {h: [(q_path, k_path)]},
"k": {h: [paths]}, "mlp": [paths]}, "lm_head": [paths]}`).
- v / mlp / lm_head = the relevant paths into that consumer.
- qk = relevant q paths × relevant k paths, then drop pairs whose own swap (the bilinear term) is irrelevant.
- k-only terms where the q side is the bias.
- Every member of a backup group is included.

The config is injected through the decompiler's resume mechanism: `input_exp_path` with `output.json` +
`oa_vecs.pt`. Constants for the excluded parts are fitted by a stage-3 run with sparsity coefficient 0, so no pruning
pressure. **Check:** masks must stay on. Fallback: our own constant fit (mean of the excluded path contributions),
compared against the learned constants.

**S3 Certify and repair** (counterexample-guided). Run the battery (§4). For each failing test:
- **R1 missing route** — the network changes, the program does not. Candidates are excluded paths into the consumers
  on the failing intervention's route. Add the one whose inclusion most increases agreement on the failing cases.
- **R2 spurious line** — the program changes, the network does not. Remove the line, or re-check its relevance at
  this context.
- **R3 misaligned line** — a line's own swap disagrees while a different path carrying the same variable is relevant.
  Re-align the line to that path.
- **R4 unrepairable within budget** — keep the best program and report the failing tests.

Iterate S2 → S3 until all tests pass or the budget is spent.

**S4 Naming.** MLP conversion, then primitive matching with the stage-1b library (soft scales). Accept a primitive
only if the line still passes its line-level tests (E013 single-variable swaps, E016-E values). Otherwise the line
keeps its numeric matrix, which is reported. Stage-2 fitted families (Toeplitz → offset, Hankel → mirror, Hungarian →
permutation, co-clustering → classes, seriation → order) come later.

**S5 Minimise and certify.** Try removing each line, least relevant first; keep the removal if all tests still pass.
Emit the code, the alignment and the certificate.

## 4. Acceptance battery (certificate contents)
All on the full domain where enumerable, else sampled with bounds; tolerance 0.90 unless stated; worst cases reported.
1. **G1** answers: sequence- and position-level agreement.
2. **Single-swap structure**: every relevant path is covered; no line irrelevant (E014 on the program).
3. **Program-level interventions up to `k_max`** (hyperparameter, default 2; E016-A2).
   - Required: singles ≥ tolerance; for k ≤ k_max, mean agreement over k-sets ≥ tolerance; worst set and share passing
     reported.
   - Reported for all k: the agreement-vs-k curve, **stratified by size** (equal number of random sets per k). For
     each k: n, mean, worst, share ≥ tolerance and its own 99% Clopper-Pearson bound (Nathan). Overall pooled numbers
     are reported in addition.
   - Larger k_max → larger programs on redundant models (19n needs all 8 heads for any size).
4. **Line-level**: single-variable swaps (E013), value interventions over each line's legal values (E016-E),
   internal agreement (E016-C).
5. **Edits**: function swaps (E016-F) and deletions (E016-G); additions (E016-H) when built.
6. **Per-position / per-class worst cases** (E016-B/D).
7. **Self-containment and readability**: no frozen LayerNorm; context-free lines (D15); named-line share; size
   (lines, heads, paths, table cells).

**Diagnostics only (not required):** arbitrary low-level combinations (E016-A), inexpressible values.

## 5. v1 acceptance on known cases
| model | the original decompiler's known failure | v1 must |
|---|---|---|
| 24 first occurrence | missing MLP0 route; value a1 = b fails; delete a1 fails | include the MLP0 paths; pass E016-E/G |
| 14 count | leak heads L0H3, L1H3 (18 paths, 4 relevant) | ≈ 4-6 paths, no leak; G1 ≥ 0.99 |
| 19n dedupe | backups dropped; collapses under combinations | include the backup group; pass program-level combinations (A2) |
| Tomita 7 (paper, no SIIT) | pruned agreeing routes: direct embedding routes into L1H0, routes into the output, MLP0 / MLP1 backup pair (E017) | include those routes; single swaps / deletions ≥ 0.9 (now 0.56-0.74 / 0.04-0.47) |

**Order (revised 2026-12-01).** InterpBench is favourable: SIIT trains non-circuit components to carry no
information, there is no LayerNorm, and the domains are tiny. So right after the three targets above, test early on
conventionally trained models: the paper's Tomita 7 and (abab)* (LayerNorm, no SIIT), and one real-model case, R4
(attn-only-2l) or R5 (circuit-seeded GPT-2 induction). Only then the remaining InterpBench models (13, 7, 103, 2, pa,
pc). Expected to transfer: the failure modes, the tests and the construction principle. Not expected to transfer as
well: compact sizes, the share of nameable lines, and how often program-level robustness holds at small size.
Comparison with the original decompiler on every battery item and on size.

## 6. Code layout
- `src/ibdecomp/construct.py`: S1 → S2 (relevance → config), S3 repair rules, S5 minimisation.
- `src/ibdecomp/certify.py`: the battery as library functions. Refactor from `scripts/e012-e016_*.py`: shared Net,
  PrimProgram, swap / value / edit runners.
- `scripts/decompile_v1.py <model>`: end-to-end run; writes `runs/V1/<model>/` (config, constants, code, alignment,
  certificate.json).

Branch: `new-primitives` worktree (`IB_DECOMPILER=prims`); our code lives in this repo.

## 7. Risks and open choices
- **Learned constants vs means** for excluded parts. Learned constants may beat means on clean answers but behave
  differently under interventions. Compare both on the battery.
- **qk pair growth** in deeper models; pair-level pruning, measured.
- **Battery cost.** The full battery is minutes to an hour per small model. The repair loop should use a fast subset
  (G1, single swaps, values on failing lines) and run the full battery at the end.
- **Redundant models** may admit no compact passing program. Report size honestly; disjunctive ("A or B") variables
  are deferred (Nathan).
- **Naming** can lower faithfulness (trend's soft "next" costs ~1 point). The acceptance rule guards this.
