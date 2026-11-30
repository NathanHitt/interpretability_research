# Speedups for the sparsity search (mask-learning pruning) — literature review (2026-11-30)

Produced by a literature-review agent; numbers are as reported in the papers it opened (URLs at the end).
Estimates marked "estimate" are the agent's extrapolations, not published results.

**Bottom line:** no published method gives a full circuit Pareto frontier in one run with validated quality. Largest
expected saving: replace the lambda sweep with Edge Pruning's target-sparsity Lagrangian, lowering the target over one
run and checkpointing; estimate ~40 runs/model → ~8-10 run-equivalents (~4-5x).

**Decompiler facts (Huang et al. 2026, App. F):** mask lr 0.1, OA lr 0.002, batch 120 (10 x 12 repeats); stop when no
mask logit in [-1,1] for 1000 steps or at 5000 steps; stage-1 lambda bisection over 10 accuracy bins (geometric mean,
x/÷5 at the edges); stages 2-3 resume each kept run with a lambda sweep. Total runs/runtime not reported.

| Method | Paper | Idea | Reported speed | Quality trade-off | Fit for us |
|---|---|---|---|---|---|
| Target-sparsity Lagrangian, moving target | Edge Pruning, Bhaskar et al. 2024, 2406.16778 (formula from CoFi, Xia et al. 2022, 2204.00408) | λ1(t−s)+λ2(t−s)², λ by gradient ascent, target ramped | one run per target; GPT-2 ~45 min/run on 1 A100/H100 | doesn't trace a frontier in one run (our extension, untested) | **High** |
| Edge Pruning vs ACDC/EAP | same, Table 1 (IOI, GPT-2 small, 96.6% sparsity, H100) | hard-concrete edge masks | 200 ex: ACDC 18,783 s, EAP 21 s, EP 2,756 s; 100K ex: EAP 12,260 s, EP 3,042 s; CodeLlama-13B ~35 h/run on 32 H100 | KL: ACDC 0.92, EAP 3.47, EP 0.25; EP = ACDC faithfulness with 2.65x fewer edges; seed IoU 0.5-0.7 | take the scheduling idea |
| Optimal ablation UGS/HCGS | Li & Janson 2024, 2409.09951 | uniform gradient sampling; masks init θ̃=1 | no runtime numbers found (≈200K/222K chars read) | IOI: 385-edge circuit, 52% fewer edges than smallest comparable ACDC, 48% lower loss | already our baseline |
| Hard-concrete L0 | Louizos et al. 2018, 1712.01312 | differentiable expected L0 | no numbers | — | estimator only |
| Continuous Sparsification (annealing) | Savarese et al. 2020, 1912.04427 | σ(βs), β ramped | CS 425 epochs (parallel) vs IMP 2550; sequential CS 4,675 | no explicit sparsity control; single-run sequential variant "considerably inferior" | medium (warning) |
| EAP-warm-started masks (HAP) | Gu, Nair et al. 2025, 2510.03282 | EAP top-k subgraph + EAP-initialised log α | IOI GPT-2: EAP 4 s, EP 2,921 s, HAP 1,579 s (1.85x) | acc 0.759 vs 0.772, logit diff 3.42 vs 3.48, KL 0.188 vs 0.190 | medium (per-step cost) |
| EAP-IG warm start | Mondorf et al. 2025, 2510.06811 | rank-normalised scores → log α | no runtimes | CPR 1.75 vs 1.59 (EAP-IG alone) | low evidence |
| Single-run multi-granular masks | Haider et al. 2025, 2512.10903 | block/head/neuron hard-concrete, fixed λ | memory 6.3 GB vs EP 33 GB vs EAP 73 GB | IOI KL 0.60 vs EP 0.36 | low-medium |
| Information Flow Routes | Ferrando & Voita 2024, 2403.00824 | one forward + attribution, top-down τ walk | ~100x faster: 5 s vs ACDC 8 min (quoted) | qualitative; τ hand-picked | medium: prefilter for paths |
| CD-T | Hsu et al. 2024, 2407.00886 | contextual decomposition, ~1 forward per source | "hours to seconds" vs ACDC | 97% avg ROC AUC vs hand circuits | medium: path scoring |
| Path patching | Goldowsky-Dill et al. 2023, 2304.05969 | path hypothesis tests | paths grow exponentially with depth; cache shared computation | — | confirms explosion |
| MIB benchmark | Mueller et al. 2025, 2504.13151 | compares EAP/EAP-IG/IFR/UGS | UGS memory-intractable at scale | EAP-IG-inputs best on CMD & CPR | attribution OK as prefilter |

**Estimated savings for our ~40 runs/model (estimates, not published):**
1. Target-sparsity Lagrangian with falling target + checkpoints: stage 1 → ~2.5-3.5 run-equivalents; stages 2-3 ~1.5
   each per kept run; total ~8-10 instead of 40 (~4-5x). Risk: path dependence (Savarese; EP seed IoU 0.5-0.7) →
   validate against the full sweep on 2-3 models.
2. Warm-start each λ from neighbour's converged masks: ~2-3x fewer steps per run.
3. Attribution-score prefilter before stages 2-3 (mask only top-k paths/QK products): ≥1.85x (HAP), likely more for
   deeper models.
4. Batch 8-16 λ values/targets in one forward pass (engineering): ~3-8x wall-clock on CPU for our tiny models.
Recommendation: (1), validated; then (3) and (4).

URLs opened: arxiv 2602.08857 (abs, html); 2406.16778 (abs, html v3); 2409.09951 (abs, html v1); 2407.00886 (abs, html
v3); 2403.00824 (html v2); 1712.01312; 2204.00408 (abs, pdf); 1912.04427 (abs, pdf); 2310.10348 (abs); 2510.06811
(html); 2510.03282 (html); 2512.10903 (html); 2304.05969 (abs, html); 2504.13151 (abs, html).
