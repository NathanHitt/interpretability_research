# Hypotheses — primitives sub-project (PH-series)

## PH1 — A small parametrised library names most matrices in known GPT-2 circuits
≈ 8-12 primitives with few parameters each (offset d; token set / class partition; sign; permutation; threshold)
name ≥ 80% of the QK / OV matrices of known GPT-2 circuit heads with ≥ 90% behavioural fidelity on their task domain.
**Test:** P3 (induction circuit), later IOI heads. **Status:** open.

## PH2 — Unconstrained forms are not names
"Feature matching qᵀk" and "signed diagonal diag(w)x" as stated are the raw bilinear / linear map; readable primitives
must constrain their parameters (block-diagonal classes, ±1 signs). A description-length criterion makes this explicit.
**Test:** P2/P3 — fidelity vs description length curves. **Status:** open.

## PH3 — Induction needs no new primitive, only composition
Induction QK = "my token equals the key's previous token" = `select(q=token, k=aggregate(select(pos: k==q-1), token),
op=k==q)`; induction OV = copy (`inp==out`). Existing primitives compose to it on the R1 domain with ≥ 90% fidelity;
"fuzzy" induction needs a class-match primitive. **Test:** P5. **Status:** **supported on GPT-2 (P3)**:
the hard eq∘offset(1) pattern replaces each of L5H5 / L6H9 / L7H10 at 97-98% agreement across periods 3-5, while a fixed
offset matches only one period (19% agreement at n = 5 for L6H9).

## PH4 — Clean-accuracy acceptance of primitives is not enough
Some primitives that keep behaviour will fail the line-level intervention test (cf. E013: names that point at the wrong
carrier). The acceptance rule must include it. **Test:** P3/P4. **Status:** open (E013 is indirect evidence).

## PH5 — The current library's numeric matrices are mostly sets, shifts and monotone maps
Most ⓐ/ⓑ-style numeric matrices in our InterpBench decompilations (e.g. trend's neighbour-fetch patterns, count's
projections) are named by set-membership, general offset/window, and monotone (order) primitives. **Test:** P4.
**Status:** open.
