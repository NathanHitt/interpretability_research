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
