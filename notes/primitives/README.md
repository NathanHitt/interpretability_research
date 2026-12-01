# Sub-project P: extending D-RASP's named primitives (P-series)

**Goal.** A library of named primitives that are (1) **minimal** — each has a short description (few parameters: an
offset, a token set, a sign, a permutation); (2) **composable** — LM mechanisms are written as combinations of them,
not as new monolithic primitives (e.g. induction = previous-token shift ∘ token match); (3) **expressive** — they name
most of the matrices in known language-model circuits (GPT-2 first) and in our decompilations, which today are often
printed as numeric matrices (ⓐ, ⓑ, …).
**Acceptance rule (ties into the main project).** A primitive replaces a matrix only if (a) behaviour is kept (as in the
original decompiler) **and** (b) the line still passes the line-level intervention test (E013): swapping the named line
must agree with swapping the network paths it stands for (restated goal, item 2).
**Readability measure.** Description length of the primitive's parameters vs. fidelity (agreement); report the curve.

## Current library (decompiler, unmodified) — inventory
- Attention, query–key: `k==q`, `k==q-1`, `k==q-2`, every 2nd / 3rd, `k==BOS`, `k==SEP`, "k is first/last", uniform.
- Attention, key only (query bias): `k==BOS/EOS/SEP`, "k is first/last", uniform.
- Output (projection): `inp==out` (copy), uniform, `out==EOS`; constant `out==BOS/EOS`.
- MLP: no_op, sharpen(n), harden (argmax), erase, exists(idx) (threshold 0.1), forall(threshold), equal(indices),
  01balance / ABbalance, binned diff(idx1, idx2); multi-source: keep_one(n), combine (Cartesian product, ≤ 10,000 cells).
- Missing for LMs: token **sets / classes**, **semantic (fuzzy) match**, **signed** copy (suppression), **successor /
  permutations**, **order relations** (greater-than), general position offsets and windows, low-rank "feature A attends
  to feature B" interactions, gating of one variable by another.

## Candidate list under evaluation (proposed by another LLM; not yet judged)
feature matching qᵀk; rank-one interaction qᵀuvᵀk; gating x⊙y; thresholding 1[x>τ]; rectification max(0,x);
signed diagonal diag(w)x; permutation Px. First reading in D-RASP terms (to be tested):
- qᵀk "feature matching" and diag(w)x are the *general* bilinear / linear map — as stated they are the raw matrix, not a
  name; useful only when constrained (block-diagonal class match; ±1 signs = copy vs suppress).
- rank-one qᵀuvᵀk ↔ `select(q∈A, k∈B)` (set membership on both sides) — promising, covers name movers / sinks.
- permutation Px ↔ successor / ordinal maps (successor heads) — promising for projections.
- thresholding already exists for MLPs (exists/forall); rectification is numeric, rarely needed on categorical variables.
- gating x⊙y ↔ "y if x∈A" — a restricted, readable form of `combine`.

## Experiments (each documented in experiment_log.md before it runs)
- **P1 literature catalogue** — recurring QK / OV / MLP operations in known GPT-2 circuits, matrix-level
  (`lit_gpt2_circuits.md`).
- **P2 library design** — candidate primitives as D-RASP ops: matrix form, parameters, op string, description length.
- **P3 fit on GPT-2** — fit candidates to the heads of the R1 induction circuit (previous-token L4H11; induction L5H5,
  L6H9, L7H10, L5H1) restricted to the R1 domain; fidelity = variance explained, behaviour when the head's matrix is
  replaced, and intervention consistency.
- **P4 coverage on our decompilations** — re-run primitive matching with the extended library on the InterpBench and
  paper models; count numeric matrices that become named; keep the acceptance rule.
- **P5 composability** — write induction (and an IOI fragment) as compositions; check behaviour on the R1 domain.

Files: `hypotheses.md` (PH*), `experiment_log.md`, `results/`.
