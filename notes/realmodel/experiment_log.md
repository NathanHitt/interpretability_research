# Real-model experiment log (R-series; append-only)

### R1 results (finished 2026-11-30) — `results/R1_log.txt`
- Domain: 10 single-token words, 4-word pattern repeated (5,040 sequences, length 9). Restricted-readout accuracy:
  96.9% of positions, 91.0% of sequences.
- Induction heads (attention score): L5H5 0.83, L7H10 0.73, L6H9 0.72, L5H1 0.49; previous-token head L4H11 0.98.
- Necessity (mean ablation, sequences unchanged): single heads ≥ 0.876 (L6H9 worst); pairs down to 0.740 (L7H10+L6H9);
  triple L5H5+L7H10+L6H9 0.671 → distributed, partly redundant (each removal costs less than its share).
- Single-swap effect (share of sequences changed): L6H9 17.9%, L4H11 14.2%, L7H10 10.0%, L10H7 6.9%, L10H11 5.5%,
  L5H5 3.3%, L3H7 3.2%, L5H1 2.5%, L2H2 2.4% → all above δ = 1%, so E*_1(δ) contains at least 9 heads.
- Next (I4 steps 2-4): per-LayerNorm check, decompile, then level-B intervention comparison.

## R2 — GPT-2 wrapper for the decompiler (planned 2026-11-30, before running)
**Goal.** Run our decompiler (`IB_DECOMPILER=ours` / `prims`) on GPT-2 small's induction circuit (I4 steps 2-4).

**1. Reduced, exact GPT-2.** The decompiler's symbolic matrices are vocab × vocab and position × position, impossible at
50,257 tokens and 1,024 positions. Build a `GPT2LMHeadModel` with the same weights:
- vocabulary = the 10 R1 words + 4 decompiler specials (bos / sep / eos / pad, all mapped to <|endoftext|>);
- positions = the first 16;
- unchanged layers, including GPT-2's real LayerNorms.

Exact on the domain by construction: the residual stream does not depend on the vocabulary size, and the logits for
kept tokens are the same rows of the unembedding. **Verify:** max |logit difference| vs the full GPT-2 on the
domain < 1e-3.
Saved to `saved_models/gpt2ind-@12l12h64d/` with `gpt2_meta.json`.

**2. Task registration in the adapter.**
- Task `gpt2ind`; tokenizer = `customTokenizer(10 words)`.
- Dataset: <bos> + s + s with s = n distinct words, **mixed n ∈ {3, 4, 5}** (identifiability, see P3).
- Labels only at the induction-determined positions of the second copy; padded elsewhere.

**3. LayerNorm check (D16).** Linearise each of the 25 LayerNorms alone and measure agreement on the full n = 3 / 4
domain plus a sample of n = 5. Then build `ln_modes`: linear where ≥ 0.99, frozen otherwise. This first decompilation
uses frozen as a diagnostic; self-contained forms come later.

**4. Smoke test.** One stage-1 pruning job with few steps, to confirm the pipeline runs end to end; report time per step.
**R2 results so far (2026-11-30).**
- **Step 1, exact reduced GPT-2** (`scripts/r2_build_gpt2ind.py`): 14-token vocabulary, 16 positions. Max |logit
  difference| vs the full GPT-2 on the domain: **0.0**.
- **Step 2, task `gpt2ind`** in the adapter (mixed periods 3/4/5). Reduced model's token accuracy on labelled positions:
  0.957, with argmax over all 14 tokens incl. specials.
- **Step 3, LayerNorm check** (`R2_ln_check.json`, `R2_ln_startflag.json`; 6,720 inputs: all n = 3 and n = 4 + 3,000
  n = 5; sequence agreement).
  - **All 25 LayerNorms constant** (the original decompiler's linear LN): **0.000** sequences (0.10 of tokens).
  - **One constant at a time:** none reaches 0.99; worst L0.ln_1 0.058 and L3.ln_2 0.074; best L0.ln_2 / L11.ln_2 /
    ln_f ≈ 0.985.
  - The scale spread (max/min) reaches 1,973× (L3.ln_1). With the start position excluded it is 1.4-5.9×. The start
    token's variance is up to 1,560× the others' (layers 2-10): GPT-2's massive first-token residual / attention sink.
  - **2-cell start-flag scale** (start token vs all others; context-free, D15): one at a time 0.978-0.994.
    **All 25 together: 0.936.**

  ⇒ For GPT-2 on this domain, a self-contained, context-free LayerNorm handling passes the 0.90 tolerance with
  2 numbers per LayerNorm (50 in total). The original constant assumption fails completely.
- **Step 4, smoke test:** stage-1 pruning job running (32,936 edges); timing pending.
**R2 step 4, smoke test.** Stage-1 pruning on the reduced GPT-2 (32,936 edges, batch 32, 3 threads, CPU, sharing the
machine with other jobs): **30 training steps in about 50 min (~100 s / step)**. A real stage-1 run (~1,000+ steps per
coefficient) is therefore days on CPU.
Options:
- MPS (C1b found it slower for small models; GPT-2 is far larger, so retest);
- restrict the edge set to the R1 circuit's relevant heads and paths first (path-relevance anchoring, E014);
- fewer, larger batches.

## R3 — Which small real models have induction / copy heads? (2026-11-30)
`scripts/induction_scan.py`. <bos> + r + r with r = 25 tokens; 64 sequences; heads scored by attention to the token
after the earlier occurrence (induction), to q−1 (previous token), and by OV copy argmax. Results in
`results/induction_scan.json` and `results/induction_scan_simple.json`. (A first version scored the wrong diagonal,
i.e. BOS attention; fixed.)

| model | test | loss 1st → 2nd copy | best induction | best prev-token | best copy |
|---|---|---|---|---|---|
| attn-only-2l | random tokens | 14.0 → 2.2 | L1H6 0.67 | L0H3 0.52 | L1H6 1.00 |
| attn-only-2l | simple words | 8.8 → 1.9 | L1H6 0.46 | L0H3 0.50 | L1H6 0.99 |
| TinyStories-2Layers-33M | simple words | 11.1 → 6.5 | L1H2 0.34 | L0H13 0.67 | L1H15 0.32 |
| TinyStories-1M | random tokens | 16.5 → 15.6 | ≈ 0.03 (none) | L2H8 0.22 | ≈ 0.03 (none) |
| TinyStories-1M | simple words | 12.2 → 11.4 | ≈ 0.03 (none) | L2H8 0.26 | ≈ 0.04 (none) |

**Conclusion.**
- TinyStories-1M shows no induction or copy heads and almost no in-context repetition benefit, even on in-distribution
  words. The literature does not claim any: the TinyStories paper's head analysis used a 1-layer model.
- TinyStories-2Layers-33M has a weak induction circuit.
- **attn-only-2l has the clean canonical circuit**: previous-token head L0H3 → induction / copy head L1H6 (copy score
  1.0). It is the recommended first real model for decompilation (2 layers × 8 heads, no MLPs).

## Planned (recorded 2026-12-01; not now — decompiler first, per Nathan)
- **R4: attn-only-2l induction decompilation.** Reuse the R2 wrapper (TransformerLens → HF GPT-2 format, exact
  vocabulary reduction, 2-cell start-token LayerNorm scales), then path relevance → construction → full test battery.
  R3 showed a clean circuit: L0H3 (previous token) → L1H6 (induction, copy 1.0); 2 layers × 8 heads, no MLPs.
- **R5: decompile published GPT-2 circuits, seeded by the circuit.** Start from the published subgraph (induction:
  L4H11, L5H5, L6H9, L7H10, L5H1 from R1; then IOI, Wang et al., 26 heads; greater-than) instead of all 33k connections.
  Run path relevance around it to catch missing parts (backups, MLP routes), decompile with the R2 wrapper, and test
  against the full GPT-2. Side result: completeness of published circuits under our standard. Caveat: published
  circuits are validated by average metric recovery with mean ablation, which is weaker than our tests.
