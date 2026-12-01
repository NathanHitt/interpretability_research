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
