# MLP dossier -> intervention-aware transcoder (plan, 2026-12-06)

Goal: an algorithm for training transcoders that stay faithful under interventions, built up from small experiments
that each settle one design choice. Stage A involves no training: understand one MLP completely first.
Status: PLAN ONLY, nothing run. Results go in `experiments/mlp_transcoder/` (one file per experiment) and a short
entry per experiment in `notes/experiment_log.md`.

## Subject
Primary: **14 MLP0** (8 -> 32 -> 8, ReLU). All 19,683 inputs enumerable; it sits in the minimal program that passes the
gate (M14); its clean meaning is known (table over count of "a"); its known problem is off-range input (M13).
Transfer subjects (Stage B7): 103 MLP2 (near-tie regime, M11-S), Tomita 7's MLPs (not InterpBench).

## Stage A — the dossier (no training)
- **A1 Input census.** MLP0's input under every intervention class (clean, swap, delete, global-mean delete, value,
  q/k, all pairs, random sets). Where the inputs lie: dimension, distance from clean inputs, clusters = "regimes".
- **A2 Function census.** The MLP is piecewise linear: one affine map per on/off pattern of its 32 neurons. Count the
  patterns visited on clean inputs vs each regime; which neurons flip; how different the affine maps are.
- **A3 What downstream reads.** Which output directions the readers (readout, L1H2, L1H3, MLP1) use, and the error
  budget per direction per regime (how much error flips an answer; extends the fragility budgets of M12).
- **A4 Where simple forms break.** Table, table + slope, interpolated count: error by regime, in the A3 metric.
- **A5 Neuron roles.** For each neuron: the variable it tracks (count, position, off-range), its on/off boundary.
Deliverable: `dossier_14_mlp0.md` + data; a list of regimes with (inputs, affine pieces, budget, which form fails).

## Stage B — tiny training experiments (each isolates one choice; judged by the full suite in the minimal program)
- **B1 Data.** Clean only / + singles / + pairs / regime-balanced sampling from A1. Which coverage is needed for
  held-out intervention types?
- **B2 Loss.** Plain MSE / MSE weighted by what downstream reads (A3) / answer loss / budget-aware margin loss.
- **B3 Architecture.** Skip term on/off; top-k latents vs a sparse mixture of linear maps (matches A2's affine pieces).
- **B4 Sparsity frontier** with the winners of B1-B3: latents x active latents vs pass rate.
- **B5 Readability.** Do latents line up with A5's variables and A1's regimes? Purity score per latent.
- **B6 Generalisation.** Held-out intervention types and held-out set sizes.
- **B7 Transfer.** The same recipe, unchanged, on 103 MLP2 and Tomita 7.

## Stage C — compose
profile regimes and budgets (A1, A3) -> regime-balanced intervention data (B1) -> chosen loss + architecture (B2, B3)
-> accept only if the program still passes the gate with the transcoder in place; otherwise keep the exact MLP.

## Already known (M11-S, 103 MLP2)
Skip term helps; intervention data lifts the worst case (0.61 -> 0.80); CE weight, BatchTopK, AuxK, longer training
made little difference; capacity helps; one near-tie regime set the pass rate. Stage A is meant to explain these.
