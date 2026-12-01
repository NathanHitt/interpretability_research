# Hypotheses

Living document. Each hypothesis has an ID, statement, status, and the experiments bearing on it.
Status: `open` | `supported` | `refuted` | `revised` | `untestable-yet`.

## H1 — SIIT models decompile back to their Tracr program
**Statement:** For InterpBench models where SIIT reached 100% IIA/SIIA, D-RASP decompilation + causal
pruning recovers a short program whose structure (selects/aggregates/MLP roles) matches the original
Tracr/RASP program the model was trained to implement.
**Why plausible:** SIIT forces circuit nodes to match the Tracr causal model under interchange and
forces non-circuit nodes to be causally inert — exactly what causal pruning should remove.
**Status:** open. **Experiments:** E001+.

## H2 — Decompiled program size tracks circuit size, not model width
**Statement:** Pruned D-RASP line count correlates with the number of nodes in the ground-truth Tracr
circuit and is roughly independent of d_model / n_heads of the SIIT model.
**Status:** open.

## H3 — Non-circuit heads are pruned away
**Statement:** The causal pruning step removes all (or nearly all) low-level nodes that the SIIT
alignment marks as non-circuit, i.e. the pruned program's surviving heads ⊆ ground-truth circuit.
Gives a precision/recall metric of decompilation as a circuit-discovery method.
**Status:** open.

## H4 — Readability depends on task type (categorical vs numerical)
**Statement:** Categorical Tracr tasks (one-hot MLP lookups, select-aggregate on tokens) yield readable
programs via the primitive library; numerical tasks (numerical MLPs, frac_prevs-style mean aggregation)
yield programs with non-primitive element-wise ops that are harder to read.
**Status:** open.

## H5 — Architecture mismatch limits applicability
**Statement:** Some InterpBench models violate decompiler assumptions (absolute positional embedding,
GPT-2 block, linearizable LayerNorm, next-token/per-position classification head). Where LayerNorm is
present, linearizing it costs match accuracy.
**Status:** mostly refuted (E001). All blockers (no LN, bidirectional attention, separate output vocab,
unembedding bias, d_head·n_heads≠d_model, per-position labels, huge logits) had exact or argmax-preserving
workarounds. Remaining real limit: the decompiler cannot handle numerical (regression) outputs (cases 3, 4, 39).

## H6 — Unigram-baseline accuracy predicts "trivial" decompilations
**Statement:** Cases whose unigram (token→output lookup) baseline already reaches ~100% match accuracy
(e.g. case 24, "first occurrence" which is really `Aggregate(Select(idx,idx,EQ), tokens)` = identity) will decompile
to programs with no attention at all, even when the Tracr ground truth contains an attention head — i.e. the
decompiler finds the *simplest sufficient* program, not the *implemented* one. SIIT trained the head to carry
the computation, so this probes whether causal pruning respects the model's actual mechanism.
**Status:** refuted for case 24 as stated — the decompiled program DID keep the attention head (L0H0), and E003a
shows the head is genuinely used (token-matching). Unigram-baseline acc 1.0 did not lead to an attention-free
program. Keep open for case 8 (identity) where the search budget issue confounds.

## H7 — Decompiled programs may implement a different but equivalent algorithm (PRIORITY after E002)
**Statement:** When a task has several equally short, behaviourally equivalent RASP implementations, the decompiled
program can differ from the Tracr ground truth (e.g. case 24: decompiler `select(token, token, k==q)` vs ground
truth `Select(indices, indices, EQ)` — identical outputs on every input). The decompiler's pruning tests
*sufficiency under optimal ablation* + sparsity, so with redundant mechanisms it keeps whichever is cheapest;
SIIT constrains only whole-node outputs (interchange interventions on head/MLP outputs), not a head's internal
selector, so the model itself may also deviate from Tracr internally.
**Test (necessity, on the ORIGINAL model):** for each kept head, ablate its q/k input paths separately
(token path only, pos path only, both) with mean / resample ablation and with interchange (swap pos embeddings
between inputs in the q/k path). Outcomes: token-only ⇒ decompiler right about mechanism; pos-only ⇒ decompiler
picked a non-used equivalent; both-needed-jointly / either-suffices ⇒ redundant implementation.
Start with case 24, then any case whose program differs structurally from Tracr.
**Status:** supported for case 24 (E003a): model uses token-matching as decompiled; Tracr's index-matching is not
used (position route unnecessary, shuffle-invariant); residual position effect is a behaviourally-irrelevant
self-preference (L5 gap). Next: repeat on other heads/cases (13's neighbour heads, 103, 2).
**Failure mode confirmed on planted ground truth (E004):** with a planted alternative mechanism that alone suffices,
the decompiler drops it from every sparse program and recruits an unnecessary head instead; with a planted copy it
keeps both but as additive (apparently jointly needed) contributions. The decompiled program can therefore differ
from what the model implements whenever the model is redundant.

## H8 — Compactness and interventional faithfulness trade off (added 2026-11-30, E010/E011)
**Statement:** for models whose behaviour under perturbation is distributed (redundancy, backups, context-dependent
heads), no program much smaller than the network predicts its response to interventions on the program's own parts;
for non-redundant models, small programs do. So decompilation should output a size-vs-intervention-consistency curve.
**Evidence:** E011 — 24, 13, 14, 2: 1-2 heads exactly consistent; pa, pc, 7, 19n, 103: 7-12 heads (≈ whole network)
needed for 99% swap consistency.
**Open:** does path-level (D-RASP) granularity give smaller programs at the same consistency (level B)? Does GPT-2's
induction circuit (documented backups) behave like the distributed or the compact case?
**Status:** supported at head level.

## H9 — Sufficient programs can depend on components the network ignores (added 2026-11-30, E012)
**Claim.** A program that matches the network's answers can contain components whose intervention changes the program's
answers but not the network's ("spurious dependence"), by (a) an approximation that turns a no-op head into a signal
carrier (attention leak), or (b) keeping one of several redundant routes (hidden backup).
**Evidence:** E012 — 3/7 natural programs (14, 7, 19n): network change ≤0.4%, program disagreement 6-98%. 14 = leak
(removing the heads fixes everything), 19n = backup L1H1 ⟂ {L1H0, L1H2} (removing breaks the program; adding backups fixes).
**Status:** supported. Implication: repair must be chosen by program-side interventions, not by relevance alone.

## H10 — Path-labelled program variables misidentify the carrier of redundantly encoded information (added 2026-11-30, E013)
**Claim.** A D-RASP variable names one path (e.g. aggregate of the token embedding). When the network carries the same
information on several paths (raw embedding and MLP re-encodings), the program's chosen path need not be the one the
network uses, so swapping that variable mispredicts the network even when whole-head swaps agree.
**Evidence:** E013 — 103: program reads `token` directly; network's fetch head ignores that path (0% change) and relies
on MLP0's copy (48%) and joint copies (99.95%). Reverse: program uses MLP0, network uses MLP1/MLP2. 17/38 variables
consistent; 8/9 programs have a failing variable.
**Implication.** Variable-level faithfulness needs either a path-aware construction (choose the path the network uses,
found by path-level swap relevance) or an alignment that maps a variable to all paths carrying the same information.
**Status:** supported (2 mechanisms checked in detail).
