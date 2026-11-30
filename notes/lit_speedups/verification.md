# Guarantees without enumerating inputs — literature review (2026-11-30)

Produced by a literature-review agent; numbers as reported in papers it opened (URLs at end). Items marked
"estimate"/"suggestion" are the agent's constructions, not published results.

**Bottom line:** no published method gives our two guarantees — (a) exact model = program agreement on every input,
(b) exact pruning safety under interventions — with much less compute than enumeration. Closest match in kind:
branch-and-bound bound propagation (CROWN-style) over token-set "boxes" on a PAIRED network (model minus program /
model minus pruned model). Not found applied to discrete-token interpretability checks (agent's construction).

| Method | Paper | Guarantee | Reported cost / scale | Softmax / LN exact? | Fit |
|---|---|---|---|---|---|
| Compact proofs | Gross et al. NeurIPS 2024, 2406.11779 | accuracy lower bound over all inputs | 1L1H attn-only, d=32, vocab 64, len 4 (Max-of-4), 151 models: brute force 2^47 FLOPs bound 0.9992; "cubic" 2^25 FLOPs bound 0.9531; sub-cubic 2^21-2^22, bounds 0.28-0.70 | softmax via convexity ("pure sequences": vocab^3·len instead of vocab^len); no LN | convexity trick transferable only to 1-layer attn-only; loses exactness; hand-written per model |
| Group ops | Wu et al. ICLR 2025, 2410.07476 | accuracy bound | S5 MLP: brute 2.20 s vs proof 0.75 s (~3x); bound 50.4% (91.7% w/o 2 failure modes) | no attn/LN | n/a |
| Modular addition | Yip et al. 2024, 2412.03773 | MLP error bound, linear time | rel. error bound 0.48-0.70 vs actual 0.03-0.05 | attn fixed | n/a |
| Transformer bound propagation | Shi et al. ICLR 2020, 2002.06622 | sound, incomplete (ℓp ball on one embedding) | ≤3 layers, hidden 256/512: 12-181 s depending on method | relaxations; LN variance term REMOVED | bounding step for B&B |
| auto_LiRPA | Xu et al. 2020, 2002.12920 | general bound propagation | — | relaxations | practical library |
| DeepT | Bonaert et al. PLDI 2021 | sound, incomplete; synonym-substitution sets | 3/6/12 layers, emb 128-256; radii 28x (SST) / 250x (Yelp) larger than CROWN; ~26-130 s/run; 2-3 orders of magnitude faster than enumerating synonym combos | LN without std division; standard LN "harms certification" | region certification beats enumeration on finite token sets when margins large |
| GenBaB (α,β-CROWN) | Shi et al. TACAS 2025, 2405.21063 | sound, complete in the limit | ViT CIFAR: 49/67, 72/92, 65/72, 56/69 verified vs 1-11 without branching; 300 s timeout; 746 s pre-optimisation | handles x·y, x/y, exp, √x | **best engine for (a),(b)** via paired encoding |
| IBP for substitutions | Jia et al. EMNLP 2019, 1909.00986 | interval bounds over substitution combos | combos exponential in length | not transformer-specific | precedent for token boxes |
| Differential verification | ReluDiff 2001.03662, NeuroDiff 2009.09943 | bounds on difference of 2 nets | NeuroDiff up to 1000x faster, 5x more accurate than ReluDiff (search results only) | ReLU only | right formulation for (b) |
| Formal circuit discovery | Hadad, Katz, Bassan ICLR 2026, 2602.16823 | circuit agrees with model over ℓp balls, under patching, minimality | α,β-CROWN, CNN/ResNet: 180-2971 s (robustness), 176-5409 s (patching); circuits 7-30 units | no transformers | same guarantee shape; paired encoding reusable |
| Certified Circuits | Anani et al. 2026, 2602.22968 | statistical stability under dataset edits | ~2.4x overhead, 1,000 subsamples | — | WRONG guarantee type |
| C-RASP verification (Kind2/SMT) | Jiang et al. IJCAI 2026, 2602.16473 | exact language equality/inclusion of PROGRAMS, all lengths | ≤300 s; Dyck-1 41.7 s, Tomita-7 59.8 s | program level only | program-vs-program only |
| SMT circuit certificates | Somani 2026, 2605.24033 | exact over finite domain: equivalence, edge necessity, invariance | ~8K params, vocab 32, 128 inputs/task (enumerated); GPT-2 quote circuit 66.6 s over 1,280 prompts | NO: softmax→sparsemax, LN fine-tuned to fixed std and folded | requires changing the model |
| Transformers → weighted automata | Agarwal et al. 2026, 2610.04569 | theory | O(k²), k = |Σ|^θ | 1 layer, no LN | n/a |

**Possible construction (agent's, untested):** (a) paired net logits(model) − logits(program); start with one box (each
position any vocab token); α-CROWN to certify argmax agreement; split a position's token set on failure; leaves are
single forward passes (complete; worst case = enumeration + overhead). (b) same paired encoding with patched
activation as a second box over donor inputs. Estimate: one CROWN pass ≈ 10-100x a forward; pays off if few positions
need splitting (e.g. 30² leaves x 100 ≈ 1e5 forward-equivalents vs 3e7 now); does NOT pay off with small margins or
standard LayerNorm (both Shi et al. and DeepT drop the variance term). Float CROWN is not a rigorous proof
(Somani used exact rationals).
**Exact savings with no paper behind them (suggestions):** first-layer (token, position) caching; prefix tries with
causal masking; per-layer value-class hashing (helps only when states collide, e.g. near-hard attention); symmetry
pessimisation for permutation-invariant tasks.
**Recommendation:** keep enumeration ≤ ~1e7 inputs; beyond, branch-and-bound with α,β-CROWN/auto_LiRPA (GenBaB) +
paired encoding, enumerating at leaves, reporting share certified by boxes vs enumeration; add cheap exact savings
anyway; Kind2/C-RASP for program-vs-program only; skip Certified Circuits; test bound tightness on one LN model first.

URLs opened: arxiv 2406.11779 (abs, pdf); 2410.07476 (abs, html); 2412.03773 (abs, pdf); 2602.16823 (abs, html — appendix
cut off); 2602.22968 (abs, html); 2602.16473 (html); 2002.06622 (abs, pdf); 2002.12920 (abs); DeepT (SRI page + pdf);
2405.21063 (html); 2606.09940 (abs); 1909.00986 (abs); 2605.24033 (html); 2610.04569 (html). Search only: 2001.03662,
2009.09943; Springer "ReLU-Catalyzed Abstraction Refinement" (login wall, omitted).
