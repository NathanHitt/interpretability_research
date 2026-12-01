# Experiment log — primitives sub-project (P-series)

## P1 — Literature catalogue of GPT-2 circuit operations (started 2026-11-30)
Survey of known GPT-2 circuits at matrix level (induction / previous-token, IOI, greater-than, docstring, successor
heads, copy suppression, ACDC circuits, attention sinks, positional heads, MLP token-class / n-gram features), mapped to
candidate D-RASP primitives with parametrisations; verdict on the proposed candidate list; proposed minimal library.
Output: `lit_gpt2_circuits.md`. Running (research agent).
**P1 result (2026-11-30).** `lit_gpt2_circuits.md` (~4,000 words). Six key claims were verified online: copy suppression,
successor heads, greater-than, talking heads, attention SAEs, ACDC / gendered pronouns. Other head indices and numbers
are marked ≈ / [unsure]. Docstring (4-layer attention-only) and concept induction (Llama-2) are not GPT-2.
Proposed library: 11 primitives, 4 already present.
- offset(d); window(w); sink + `.or_sink()` default.
- eq[π, σ, excl_self]: token equality up to a partition, with a sign.
- cls(A, B, w): query in set A × key in set B.
- prev_in(S, d) [speculative].
- copy(σ, S): copy or suppress on a set.
- succ(O, k): successor along an ordering.
- order(O, rel): greater-than.
- cls_out(π→T, σ): class-to-token output.
- ngram / in(π) MLP lookups.

Verdict on the candidate list:
- qᵀk too general (specialise to eq / eq[π]).
- Rank-one → cls / cls_out with set indicators.
- Gating covered by combine.
- Threshold covered; the LM need is `order`.
- max(0,x) dropped.
- diag(w) only as copy(±, S).
- Px only as succ or named maps.

Advice: fit templates by least squares and report the residual, since most GPT-2 heads are polysemantic.
Next: P2 (implement candidates as D-RASP primitive matrices with description lengths); P3 (fit on the R1 heads).

## P2 — Stage-1 library implemented (2026-11-30)
New decompiler branch **`new-primitives`** (git worktree `external/decompiling_transformers_prims`, branched from
`selective-ln`; tag `prims-stage1`, commit 31824a2). Select with `IB_DECOMPILER=prims` (adapter). Originals untouched:
`main` = upstream (tag `huang2026-original`), `selective-ln` = our LayerNorm change.
Stage 1 = **template** primitives (fixed by a few parameters + tokenizer, no fit to the target matrix; plug into the
existing greedy search unchanged), in `crasp/scripts/patching/primitives_lm.py`:
attention offset(d=2..8), window(w=2..6), past (k<q), mirror(c) (k==c−q), pairswap(p), neq, num_lt / num_gt / num_succ;
outputs suppress (−copy), succ / pred, gt / lt / ge / le (numeric tokens). Library size: attention 10 → 48, outputs 3 → 10.
Bug found upstream: `third_diag` builds offset 3 but prints "k==q-2"; label fixed on the branch.
Stage 2 (planned): **fitted** primitives whose parameters come from the target matrix — cls(A,B), eq[π] class match,
cls_out(π→T), copy(±, S) on a set — need parameter storage in the saved primitive config.

## P4 — Coverage on our decompilations with the stage-1 library (planned 2026-11-30, before running)
For the chosen programs of 24, 13, 14, 2, 7, 19n, 103 (E002): copy each run to `runs/P4/<model>/` (keeping
converted_mlp.pt; dropping attention_primitives / drasp_code*), re-run primitive matching with `IB_DECOMPILER=prims`.
Compare with the original library: interactions named by a predefined primitive vs left numeric (rounded matrix or
none), code lines, acc_match after primitives; then line-level intervention consistency (E013 test) of the new code.
Expectation (PH5): reverse's 330×330 attention matrix → mirror; swap-neighbours' fixed pattern → pairswap; trend's ⓐ/ⓑ
→ offsets; counting tasks' projections partly → order primitives.

## P3 — Primitive fits on GPT-2's induction circuit (planned 2026-11-30, before running)
**Domain.** R1 words (K = 10 single-token words), sequences <|endoftext|> + s + s with s of n distinct words, **mixed
periods n ∈ {3, 4, 5}** (all permutations for n = 3, 4; 3,000 sampled for n = 5). Mixing periods is essential: with a
single n the induction target is always at the fixed offset q−n+1, so a plain positional offset would fit as well as the
true mechanism (non-identifiability, cf. Result 3).
**Heads.** Previous-token L4H11 (also L3H7, L2H2); induction L5H5, L6H9, L7H10, L5H1 (also L10H7, L10H11) — from R1.
**Candidate primitives.** Attention: offset(1); induction = eq ∘ offset(1) ("key whose previous token equals my token",
a composition of two existing primitives); controls: fixed offset(n−1) for each single n, to BOS, uniform. OV: copy
(inp==out on the 10 words), suppress, none.
**Metrics.**
(a) attention mass on each primitive's target set (second-half queries for induction; all queries ≥ 2 for previous-token);
(b) OV copy score: share of the 10 words whose own logit is the largest under the head's OV circuit (LayerNorms
    approximated by unit-norm scaling; standard approximation, noted), plus diagonal minus off-diagonal mean;
(c) behaviour: replace each head's attention pattern by the primitive's hard pattern (uniform over its target set, BOS if
    empty), alone and all heads jointly; agreement with the unmodified model's restricted readout, and accuracy.
**Expectations (PH3).** Previous-token ≈ offset(1); induction ≈ eq ∘ offset(1) across all periods, while each fixed
offset fits only its own period; OVs of induction heads ≈ copy.
**P3 results (2026-11-30)** — `results/P3_gpt2_induction.json`, 1,027 s. Model accuracy (restricted readout):
n = 3/4/5: 0.963 / 0.970 / 0.975.

**Attention mass on the primitive's target set** (second-half queries for induction heads):

| head | offset(1) | eq∘offset(1) | to BOS | offset 3 (fits n = 4 only) |
|---|---|---|---|---|
| L4H11 (prev-token) | 0.97 / 0.97 / 0.97 | — | 0 | — |
| L5H5 | — | 0.79 / 0.81 / 0.82 | 0.15-0.18 | 0.00 / 0.81 / 0.01 |
| L6H9 | — | 0.78 / 0.81 / 0.82 | 0.13-0.20 | 0.01 / 0.81 / 0.01 |
| L7H10 | — | 0.71 / 0.74 / 0.76 | 0.14-0.24 | 0.02 / 0.74 / 0.01 |
| L5H1 | — | 0.22 / 0.37 / 0.46 | 0.50-0.75 | — |

Secondary previous-token heads L3H7 and L2H2 put about 0.57 on offset(1). The remaining attention of the induction heads
is mostly on the start token (a sink).

**OV copy score** (share of the 10 words whose own logit is the largest):
- L4H11 0.8, L6H9 0.8, L5H5 0.7, L7H10 0.4, L5H1 0.2.
- L10H11 1.0 (a strong copier).
- **L10H7: copy score 0.1, suppress score 0.4, diagonal minus off-diagonal −4.0**, i.e. a negative copy. L10H7 is the
  known copy-suppression head (McDougall et al. 2023), recovered independently here.
- Caveat: LayerNorm is approximated, direct path only.

**Behaviour** (head's attention replaced by the hard primitive pattern; agreement with the unmodified model, n = 3/4/5):
- L4H11 := offset(1): 0.996 / 0.998 / 0.998.
- Single induction heads := eq∘offset(1): L5H5 0.975 / 0.981 / 0.972; L6H9 0.979 / 0.984 / 0.976;
  L7H10 0.974 / 0.979 / 0.970; L5H1 0.964 / 0.952 / 0.931.
- The same heads := fixed offset 3: good only at n = 4 (L6H9 0.742 / 0.956 / **0.193**).
- All 5 main heads := primitives: 0.938 / 0.928 / 0.913. **Accuracy rises** to 0.994 / 0.994 / 0.997 (model 0.963-0.975).
  The idealised primitives fix the network's own mistakes, which is what most of the disagreement is.
- Controls: 4 induction heads := fixed offset 3 gives 0.010 / 0.893 / 0.000; := uniform gives 0.31 / 0.18 / 0.09.

**Conclusions.**
- PH3 supported: induction = composition of existing primitives (token match ∘ previous-token shift), with no new
  primitive needed. Mixing periods rules out the fixed-offset confound, which fits exactly one period.
- New primitive needs confirmed on real heads:
  - `suppress` (negative copy; L10H7);
  - an explicit sink default (`.or_sink()`): 15-25% of induction-head attention goes to the start token, and L5H1 is
    mostly sink, i.e. conditional;
  - graded copy strength (copy scores 0.2-1.0).
- Faithfulness caveat: the named version is cleaner than the network. Agreement 91-94% with all heads named, while
  accuracy goes up. The residual (sink weight, fuzzy matches, the network's own errors) is exactly what the
  line-level test must report.

## P3b — Do the NEW primitives help on GPT-2? (planned 2026-11-30, before running)
**Test 1: sink default on induction heads (`.or_sink(w)`).** Replace the attention of L5H5 / L6H9 / L7H10 / L5H1 by
(1−w)·[eq∘offset(1)] + w·[BOS], w ∈ {0, 0.1, 0.2, 0.3, fitted = the head's measured BOS share}. Domain and metric as P3
(mixed periods 3/4/5, 1,000 sequences per period). Passes if agreement rises clearly above plain eq∘offset(1) (P3:
97-98% per head, 91-94% jointly).
**Test 2a: successor (`succ`).** Ordered token classes:
- numbers " 1" … " 20";
- weekdays " Monday" … " Sunday";
- months " January" … " December".

For every head: the OV circuit restricted to each class (token → token logits, LayerNorm approximated as in P3).
Template fit by R² of row-centred matrices against copy, succ, pred, gt, lt, suppress. Also the argmax share for succ
and copy. Behavioural check on the top succ heads: prompts "x₁ x₂ x₃" counting up within a class (e.g. " 3 4 5"); does
mean-ablating the head reduce the model's successor prediction?
**Test 2b: greater-than (`gt`).** Prompts "The war lasted from the year 17YY to the year 17" (Hanna et al. 2023), YY =
02 … 98 where "YY" is one token. Matrix [YY → next-token logits over the YY tokens], from:
- the full model;
- the direct contribution of MLPs 8-11.

Fit templates gt / lt / copy / succ (row-centred R²). Plus the probability mass on tokens > YY versus < YY.
**Readout.** For each new primitive: does it describe a GPT-2 component better than the existing primitives (copy /
constant)? If yes → evidence for the library; if no → drop or revise.
**P3b results (2026-11-30)** — `results/P3b_new_primitives.json` (rerun after two fixes: n = 3 has only 720
sequences; template fits now require a positive scale, since row-centred `lt` with a negative scale imitates `gt`).

**Test 1, `.or_sink(w)`.** Agreement for n = 3/4/5, plain → with the fitted sink share:
- Single heads gain modestly: L5H5 0.975 / 0.985 / 0.976 → 0.981 / 0.987 / 0.976; L7H10 → 0.976 / 0.992 / 0.988
  (best w = 0.3: 0.986 / 0.990 / 0.987).
- The conditional head gains the most: **L5H1 0.964 / 0.953 / 0.931 → 0.986 / 0.983 / 0.976 at w = 0.6**.
- All four induction heads together: 0.938 / 0.931 / 0.912 → **0.956 / 0.961 / 0.959**.

Verdict: useful, keep as a modifier; essential for conditional heads.

**Test 2b, `gt` (greater-than, 97 start years).**
- 92.5% of the probability goes to later years versus 2.5% to earlier ones.
- Row-centred R², template → full model / MLPs 8-11 direct: `gt` 0.54 / 0.67; copy 0.01 / 0.00; succ 0.03 / 0.01;
  lt 0 / 0.
- Verdict: **strong support** — the existing library cannot describe this computation; `gt` explains two thirds of
  what the late MLPs write.

**Test 2a, `succ`.**
- Across all 144 heads, successor is the best template for at most 2-3 heads per class. Copy is best for 60-70 heads;
  gt or lt for about 30 each; suppress for 16-22.
- The top succ-ranked heads (L11H10, L11H3, L7H5, L5H10) are really copiers (copy argmax 0.65-1.0, succ R² ≤ 0.06).
- Knocking out any single one leaves counting prompts unchanged (accuracy 1.0, successor log-prob −0.21 → −0.20 / −0.22).
- Verdict: **not supported here**, with a caveat. Gould et al. (2023) find successor heads using "effective embeddings"
  (token embeddings passed through MLP0). Raw embeddings (used here) may hide the successor structure, so this may be a
  measurement artefact. Re-test with effective embeddings before dropping `succ`.

**Side findings.** `suppress` is common: it is the best template for 16-22 of 144 heads per class, consistent with
copy-suppression and negative heads. Ordinal templates (`gt` / `lt`) fit about 30 heads per class: ordinal structure
is widespread.
**P4 results (2026-11-30), 6/7 models** (`results/P4_compare.json`; histogram still post-processing).

**No new primitive was accepted on any model.** Named / numeric interactions and code lines are unchanged:
- 103: 2 / 1;
- trend: 1 / 3;
- count: 2 / 7;
- dedupe: 1 / 6;
- reverse: 2 / 3;
- 24: 3 / 0.

acc_match changes by at most ±0.0015. The new primitives were tried: the logs show offsets, windows, past, mirror and
pairswap evaluated. Reasons they were rejected:
1. **Product variables.** Reverse's select is over `token_x_pos` (the Cartesian product built by MLP0, a 330×330
   matrix). The mirror structure lives on the position factor, and template primitives assume a single simple
   variable. Needed: factor-wise primitives, e.g. mirror on pos ⊗ uniform on token.
2. **Bidirectional models need forward offsets.** Trend's ⓑ (L0H1) has each row's maximum at k = q+1 ("next token").
   The library only has backward offsets (k = q−d). ⓐ (L0H0) is k = q−1, i.e. the existing second_diag.
3. **Hard templates fail at boundaries.** second_diag for trend's L0H0 gives acc_match 0.806 < threshold 0.958 (96% of
   before). Only the hard ×1e4 scaling is tried (`only_default_scalars`). Edge rows (first position, BOS) behave
   differently in the network. Needed: boundary-aware variants (offset with a fallback, like `.or_sink()`), soft scales.
4. **Counting-task projections** map MLP-table variables (abstract values) to outputs. Numeric `gt` / `lt` / `succ`
   assume numeric tokens on both sides. Needed: stage-2 fitted ordinal maps.

**Conclusion.** Stage 1 names nothing new on InterpBench; PH5 is not supported as implemented. Concrete fixes:
- forward offsets;
- boundary fallbacks and soft scales;
- factor-wise primitives on product variables;
- fitted ordinal maps (stage 2).

GPT-2 (P3/P3b) showed `gt` and `or_sink` are real needs. InterpBench shows the library must handle product variables
and boundaries to be used at all.

## P2b — Stage-1b library fixes (planned 2026-11-30, before running)
Fixes for the four P4 gaps, on branch `new-primitives`:
1. **Forward offsets** k == q+d (d = 1..8) and a symmetric window |k−q| ≤ w, for bidirectional models.
2. **Soft scales**: run the greedy search with `only_default_scalars = False` (scales 1e4, 100, 10, 1, 0.1, 0.01), so a
   positional pattern need not be hard at the boundaries (env `PRIMS_SOFT=1` in `scripts/postprocess.py`).
3. **Factor-wise primitives on product variables** (`token_x_pos` from MLP `combine`, index = token·P + pos):
   - attention `posfactor[π]` = ones(V) ⊗ π and `tokeq_posfactor[π]` = I(V) ⊗ π, with π ∈ {mirror(c), pairswap(p),
     offsets ±d, diag};
   - output `copy_token_factor`: P[(t, p), out] = 1[t = out].
4. Stage 2 (fitted ordinal maps for abstract MLP values): deferred.

Then P4b: re-run primitive matching on trend (13), reverse (2), swap neighbours (103) and the rest, and compare with P4.

## P3c — `succ` with effective embeddings (planned 2026-11-30, before running)
As P3b test 2a, but the token side uses Gould et al.'s effective embeddings: E_eff = W_E + MLP0(LN(W_E)), i.e. tokens
passed through the first MLP. Classes: numbers 1-20, weekdays, months. Also check the head reported in the literature
(L9H1). Template fits (copy / succ / pred / gt / lt / suppress, positive scale) and argmax shares; then the behaviour
check on counting prompts for the best succ head (mean-ablation; plus a combined ablation of the top heads, since
single heads showed no effect in P3b).
**P3c results (2026-11-30)** — `results/P3c_succ_effective.json`. With effective embeddings (W_E + MLP0), the
successor head appears: **L9H1** (the head reported by Gould et al. 2023).

| class | successor argmax share | succ R² | copy R² | gt R² |
|---|---|---|---|---|
| numbers | 1.00 | 0.27 | 0.16 | 0.19 |
| weekdays | 1.00 | 0.36 | 0.02 | 0.12 |
| months | 0.91 | 0.30 | 0.07 | 0.17 |

`succ` is its best template in every class. The next-best heads, L6H1 and L8H8, have partial successor structure.

**Behaviour** (2-item counting prompts, e.g. " 3 4" → " 5"):
- the model gets 81.8%;
- mean-ablating L9H1 drops it to 51.5% (log-prob of the successor −0.99 → −1.54);
- ablating the top 3 succ heads gives 48.5%.

**Verdict.** P3b's negative result was a measurement artefact of raw embeddings. `succ` is a real GPT-2 primitive:
one head implements it, and that head is causally needed.

**Caveats.**
- The control set (L2H5, L3H3, L8H8) accidentally included L8H8, a top-3 succ head, so it is not a clean control.
  Its accuracy went up (0.909), so the drop from ablating L9H1 is still specific.
- R² values are moderate (0.27-0.36), so L9H1 does more than successor alone; the residual must be reported.
**P3c follow-up: what L9H1 does beyond "exactly next"** (`results/P3c_L9H1_residual.json`).

Mean output push by offset (output − input), numbers: −2: −1.2, −1: 2.7, 0: 15.3, **+1: 20.8**, +2: 14.8, +3: 8.8,
+4: 5.2. Weekdays and months show the same shape, peaking at +1.

| template | R² (numbers / weekdays / months) |
|---|---|
| hard succ | 0.27 / 0.36 / 0.30 |
| succ + gt | 0.37 / 0.37 / 0.35 |
| graded "later items decaying with distance" (τ = 3 / 1 / 2) | **0.56 / 0.51 / 0.52** |

Numbers additionally copy the input (offset 0: 15.3).

**Implication for the library.** Real heads implement graded versions of crisp operations. Primitives need a
sharpness / decay parameter (`succ(τ)`, i.e. near-after with decay), and the unexplained remainder (~45% here) must be
reported.

## P3d — Is naming L9H1 `succ` faithful? (behaviour and interventions; planned 2026-11-30, before running)
**Named line.** `project(inp = token attended by L9H1, op = T)`: L9H1's direct contribution to the class-token logits is
replaced by Σ_k A[q,k] · c · T[tok_k]. A is the head's real attention and T a named table over the class.
T variants:
- hard succ;
- graded succ (decay τ from P3c per class);
- copy (wrong-name control);
- the head's own effective-embedding OV table (approximation baseline, no naming).

One fitted strength c per variant (least squares against the real direct logits); rows centred.
Indirect effects of L9H1 through layers 10-11 are kept real. This isolates the naming of its output line.
**Prompts.** 2- and 3-item counting prompts within numbers (1-20), weekdays and months. Readout = argmax over the
class tokens.
**G1.** Agreement of the named version with real GPT-2, no intervention.
**G2.** Swap L9H1 with its value on a donor prompt (10 random donor orders). In GPT-2: L9H1's output := its donor value.
In the named version: the same swap, then the direct contribution := named table applied to the donor's attention and
tokens. Agreement of answers, and how often the swap changes GPT-2's answer.
**P3d results (2026-11-30)** — `results/P3d_succ_faithful.json`; 63 counting prompts, 10 donor orders each.
L9H1's direct contribution to the class logits is replaced by the named line; everything else is real GPT-2.

| name for L9H1's output | G1: same answers, no swap | G2: same answers under swaps | G2 on swaps that change GPT-2's answer (≈17%) |
|---|---|---|---|
| graded succ | 0.984 | 0.941 | **0.813** |
| hard succ | 0.984 | 0.930 | 0.755 |
| copy (wrong name) | 0.952 | 0.898 | 0.427 |
| none (direct effect removed) | 0.952 | 0.911 | 0.528 |
| own OV table (no naming) | 0.984 | 0.975 | 0.887 |

**Verdict.**
- The `succ` name is faithful at the project tolerance: G1 98%, G2 93-94%.
- On the informative swaps it predicts GPT-2's changes 81% of the time (graded) vs 53% with no direct effect: the name
  carries real causal content.
- The wrong name (copy) is worse than nothing: 43%.
- The gap to the head's own table (89%) is the cost of naming.
- Graded beats hard, consistent with the R² ordering. R² was a useful screen, but G1/G2 are the decision.

**Caveats.**
- Only the direct (output) line is named; L9H1's effect through layers 10-11 is kept real.
- Donor orders are drawn per variant, so the changed-swap rates differ slightly between rows.
**P4b results (2026-11-30)** — stage 1b library, soft scales (`results/P4b_compare.json`, code in `runs/P4b/`).
- **Reverse (2): fully named.** Named 2 → 5, numeric 3 → 0, code lines 7 → 5, acc_match 0.990 → **1.000**.
  `s1 = select(q=token_x_pos, k=token_x_pos, op=(pos: k==10-q))`; `logits = project(a1, op=(out==tok(inp)))`.
  This is the textbook reverse algorithm: attend to the mirror position and copy its token. It uses
  `posfactor_mirror_10` (a factor-wise primitive on the product variable) and `copy_token_factor`.
- **Trend (13):** the next-token head (L0H1) is now named `select(q=pos, k=pos, op=(k==q+1), strength=10)`, a forward
  offset with a soft scale. acc_match 0.994. The previous-token head (ⓐ) is still numeric: the greedy search tries L0H0
  first, before L0H1 is named.
- **Swap neighbours (103):** unchanged. `pairswap` is close but differs at the last position and BOS (hard pattern);
  not accepted.
- **Fix made:** code generation asserted the hard scale. It now prints soft primitives with their strength (branch
  commit).

Conclusion: the P4 gaps were the real blockers. Product-variable factors and forward offsets turn reverse into fully
named, exact code. Remaining: greedy order (one pass), boundary rows, stage-2 fitted families.
**Pending:** line-level intervention test (E013) on the new reverse / trend code.

## P4c — Line-level intervention test of the renamed code (planned 2026-11-30, before running)
E013 (level B v2: head swaps + single-variable swaps on the readable program) applied to the P4b programs of reverse
(2) and trend (13). Run with `IB_DECOMPILER=prims` (new primitive names) and `PROGRAM_ROOT=P4b`; output
`runs/E013/levelB2_<model>_P4b.json`. Compare with the original-library code (E013). Acceptance: new names keep G1/G2
within tolerance and do not make variable-level agreement worse.
**P4c results (2026-12-01)** — `runs/E013/levelB2_{2,13}_P4b.json` vs the original-library code (E013).

**Reverse (2).**
- Clean: 0.990 → **0.9998**. Head swaps, mean / worst: 0.990 / 0.989 → **0.9997 / 0.9986**.
- Variables: mlp-2 0.012 → 0.998; attn_output-3-0-mlp-2 0.015 → 0.933; attn_output-3-0-mlp-0 0.989 → 0.998.
- Still failing: mlp-0, mlp-1, attn_output-3-0-mlp-1 (≈ 0.0001). These are lines tied to MLP copies the network does
  not depend on alone (E013 wrong carrier; E014 backup MLPs).

**Trend (13).**
- Clean: 0.972 → 0.967. Head swaps, mean / worst: 0.972 / 0.969 → 0.965 / 0.955. The soft k==q+1 name costs about
  1 point.
- mlp-0 is still at 0.002 (wrong carrier).

**Conclusion.** The new names pass the line-level tests at head level and, for reverse, improve faithfulness as well
as readability. Remaining variable-level failures are alignment (path) problems, for the path-aware construction, not
naming problems.
