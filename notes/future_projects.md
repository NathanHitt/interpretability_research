# Future project ideas (not in scope of the current project)

## F1. How much of a language model can be named? (Nathan, 2026-11-30)
Decompile a whole LM (GPT-2 small first) into D-RASP-style matrices, per head and per path type, on structured token
subsets or an SAE / transcoder feature basis. Then discover primitive families unsupervised, with representations
invariant to trivial transformations: token relabelling, scale / softmax temperature, position shifts, sink columns.

Candidate methods:
- mixture of structured families (Toeplitz / Hankel / permutation / block / triangular / low-rank) with MDL or BIC
  selection;
- CP / non-negative tensor decomposition across all matrices, with structured fits of the atoms;
- invariant embeddings (Gromov-Wasserstein, exchangeable-matrix networks, contrastive augmentation);
- library learning by compression (DreamCoder / Stitch; LILO-style automatic naming).

Names are accepted only if they pass behaviour + line-level swap + value interventions (this project's tests).

**Questions.**
1. The coverage curve: share of heads / paths explained vs library size.
2. Universality of families across seeds and models.
3. Scaling with model size.
4. Automatic composition into known algorithms (induction, IOI).
5. What the unnamed remainder is.

**Hard parts.** Scale (path explosion; R2 smoke: 33k edges on a 10-word domain), choice of basis (tokens vs features),
invariances, MLP naming, the tail.

**Related.** Unsupervised head taxonomies (QK spectral clustering; Projection Kernel similarity; co-activation
clustering = proposal only). Auto-labelling (Bills et al. 2023; context look-up heads 2402.15055). Universal neurons
(Gurnee et al. 2024). Library learning (DreamCoder, Stitch, LILO). Learning Transformer Programs (Friedman et al. 2023).
Structured-matrix maths: displacement rank, structured low-rank approximation, Hungarian assignment, co-clustering,
seriation, robust PCA, Butterfly / Monarch.
