# Speedups for intervention checks (patching / attribution) — literature review (2026-11-30)

Produced by a literature-review agent; numbers as reported in papers it opened (URLs at end). Items marked "estimate"
are the agent's derivations for our setup, not published results.

**Key point for certification:** gradient attribution gives a RANKING, not a guarantee. On the one published
like-for-like scatter (EAP vs exact edge patching, docstring task, 4-layer attention-only model) R² = 0.27, slope 0.531.
Known false-negative modes: attention saturation, direct/indirect cancellation, LayerNorm, embedding edges — likely our
regime (near-hard RASP-like attention). → use attribution to order work; certify "irrelevant" only by exact patching.

| Method | Paper | Approximates | Reported cost | Accuracy vs exact | Caveats | Scale |
|---|---|---|---|---|---|---|
| Attribution patching (AtP) | Nanda 2023 (blog) | 1st-order Taylor of patching | 2 fwd + 1 bwd for all patches (~30,000x asymptotic estimate, GPT-2 XL) | qualitative: bad for resid stream/MLP0, good for heads | saturation, LN ("freezing LN scale pretty broken" if LN is a real nonlinearity) | GPT-2 S |
| EAP | Syed, Rager, Conmy 2023, 2310.10348 | AtP on every edge | 2 fwd + 1 bwd for all edges | R² 0.27 vs exact (docstring); ROC AUC vs human circuits: IOI 0.904 (ACDC-KL 0.868), Greater-Than 0.896 (0.849), docstring 0.976 (exact 0.978, ACDC 0.982) | zero grad with KL at clean input; recommend EAP then ACDC | GPT-2 S; 4L attn-only |
| ACDC (exact) | Conmy et al. 2023, 2304.14997 | greedy exact patching | IOI H100: 18,783 s vs EAP 21 s (200 ex); 40,759 s vs 43 s (400 ex) ≈ 900x | exact but greedy/order-dependent; IOI high sparsity KL 0.69 | — | GPT-2 S |
| EAP-IG | Hanna et al. 2024, 2403.17806 | integrated gradients, m steps | ≈ m x EAP (m=5; m=2 unfaithful on Greater-Than) | ≥ EAP faithfulness on 6 tasks; neither matches exact on IOI (~0.6 vs >0.8) | — | GPT-2 S (+XL, Pythia-2.8B) |
| AtP* | Kramár et al. 2024, 2403.00745 | AtP + QK fix (exact softmax for q/k patches) + GradDrop | QK fix < 2 extra fwd; GradDrop +L bwd (→ (L+1)/2) | beats subsampling/blocks/hierarchical patching on cost-of-verified-recall | false negatives: saturation, cancellation; gives statistical bound on misses (top-K + subsampled patching + Welch t-test) | Pythia 410M-12B |
| Subnetwork probing | Cao et al. 2021, 2104.03514 | learned masks | — | ACDC beats it (per Syed) | weights/nodes, not edges | BERT |
| Edge Pruning | Bhaskar et al. 2024, 2406.16778 | hard-concrete edge masks | 2,756 s (200 ex); 3,042 s at 100K ex vs EAP 12,260 s; Tracr: 720-6,000 steps | KL 0.20 vs EAP 3.78 vs ACDC 0.88; recovers both Tracr circuits exactly | seed IoU 0.5-0.7 | GPT-2, Tracr, CodeLlama-13B |
| Optimal ablation + UGS | Li & Janson 2024, 2409.09951 | mask learning + fitted constants | runtime not found (45% read) | IOI 385 edges, 52% fewer than ACDC at comparable Δ | memory-bound at scale (MIB) | GPT-2 S |
| Position-aware EAP | Haklay et al. 2025, 2502.04577 | EAP per position | graph grows (IOI 0.59M edges GPT-2 S) | similar faithfulness, far fewer edges | needs span schema (trivial for fixed length) | GPT-2 S, Llama-3-8B |
| EAP-GP | Zhang et al. 2025, 2502.06852 | IG along adaptive path | — | up to +17.7% faithfulness | — | GPT-2 S/M/XL |
| RelP | Rezaei Jafari et al. 2025, 2508.21258 | AtP with LRP coefficients | as AtP | MLP outputs GPT-2 L: Pearson 0.956 vs AtP 0.006 | needs LRP rules (LN/attn not checked) | GPT-2 L |
| MIB | Mueller et al. 2025, 2504.13151 | benchmark | exact O(#edges), EAP O(1), IG-inputs O(5), IG-acts O(5L) | EAP-IG-inputs best on average; InterpBench AUROC: EAP-IG-acts 0.81, EAP 0.78, IG-inputs 0.71, random 0.44 | OA/exact intractable at scale | GPT-2..Llama-8B, InterpBench |
| HAP | Gu et al. 2025, 2510.03282 | EAP subgraph then Edge Pruning | "46% faster" | "without reducing faithfulness" | abstract only | GPT-2 IOI |

No paper found proposing many-separate-edges-per-forward patching; AtP*'s subsampling/hierarchical baselines are
closest and lose to AtP. Group patching cannot certify single-edge irrelevance (cancellation).

**For our check (b), single-edge interchange relevance (estimates):**
- EAP with clean-input gradients is donor-independent: cache edge activations over the domain, one forward + ~T
  backward (per-position margin) per input; scores are dot products (a_e(x') − a_e(x))·∇. Cost reduction ≈ E·D/T
  (~100-400x for a 3-layer 4-head model with D=10 donors, T=10). EAP-IG loses donor independence (~E/10 speedup).
- Recommended exact procedure: rank with AtP* (QK fix); exact-patch high-score edges with early exit (first flip
  confirms relevance); full exhaustive sweep only for low-score edges (only "irrelevant" needs certifying); batch
  (edge, input, donor) triples; recompute only downstream layers; deduplicate donor values (edges take few distinct
  values on RASP-like models).
**For (c), mask-learning pruning:** EAP-IG/EAP-OA ranking → exact threshold search over the domain (seconds-minutes),
then one warm-started ramped mask run restricted to the top-k subgraph only if the circuit is too large (estimated
1.5-3x from warm start/HAP; up to 10-40x fewer runs from a ramped target, extrapolated).
**Sanity check first:** measure EAP vs exact correlation on 1-2 of our models.

URLs opened: neelnanda.io attribution-patching (truncated) + greaterwrong mirror; arxiv 2310.10348 (abs, pdf);
2403.00745 (abs, html ~53%); 2403.17806 (abs, html); 2406.16778 (abs, html); 2502.04577 (abs, html); 2504.13151 (html
first half); 2508.21258, 2502.06852, 2510.03282, 2104.03514, 2304.14997, 2407.14494 (abstracts); 2409.09951 (abs, html
~45%). Snippet only: 2510.06811, 2510.25786.
