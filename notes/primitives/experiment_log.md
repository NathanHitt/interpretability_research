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
