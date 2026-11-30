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
