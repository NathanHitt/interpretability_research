# Faithful D-RASP decompilation of InterpBench transformers: review of three designs and a synthesized method

## 1. Summary

**Answer to the end goal, stated honestly.**

- **(A) Proving a decompiled program is the model's internal algorithm.** This cannot be proven in an absolute sense.
  - With unrestricted alignment maps, every algorithm is an abstraction of every suitably injective network (Sutter et al.), so the claim would be vacuous.
  - Under behavioural, sufficiency and interchange criteria, several non-equivalent explanations normally coexist (Méloux et al.).
  - What can be proven is a relative statement. Fix four things in advance: a finite, model-defined alignment class (the D-RASP path / QK-product sites with anchored readouts), an intervention family Ω (per-edge interchange, i.e. resampling from real inputs), the finite input set X, and an output metric. A given program can then be proven, or refuted with a counterexample, to be an exact uniform constructive abstraction of M at L4, to agree representationally at L5, and to be minimal at L3. On InterpBench's enumerable cases (|V|≤5, N=9), most of these are finite computations rather than statistical estimates.
- **(B) A decompiler that recovers the faithful algorithm by construction.** This is possible in the same relative sense.
  - Under exact per-edge interchange semantics, the set of edges that matter in some context, E\*, is unique and needs no optimisation (Prop. 1 below). It contains every minimal sufficient set.
  - The coarsest program consistent with all interchanges, the canonical quotient Q, is unique up to relabelling (Prop. 3).
  - What stays non-unique is (i) how Q is rendered into library primitives, which can disagree off the reachable domain, and (ii) which minimal sufficient subset of E\* is chosen. The method reports both as explicit equivalence classes, with separating experiments. It never picks one silently.
- **What this changes about the current pipeline.** The current decompiler certifies only L2: sufficiency under optimal ablation with learned constants, at ≥90% match on-distribution. Under the proposed semantics, the reported "program" is a certified object (E\*, Q, alias classes, redundancy DNF) indexed by its declared assumptions. The existing pruner is kept, but only as a fast proposal generator.
- **Case 24, the key conceptual point.** At fixed length N=9, Tracr's `index==index` selector is an input-independent attention pattern. In interchange terms it is a mechanism constant, not a variable. So "token==token vs index==index" is not a question about outputs. It is decided by whether the attention-pattern / QK-product site of the head varies with token repeats, which is checkable both from the weights (a QK table certificate) and by k-side interchanges. The site set must therefore expose attention patterns and QK products as separate sites. Ablation-based sufficiency cannot settle this question.
- **Case 13, first step.** Before reading 12% agreement as "the SIIT model implements a different algorithm", rule out a conversion or label artefact (output-token map, next-token shift, the k==q+1 offset convention). InterpBench reports 100% validation IIA/SIIA for its released models, so a 12% gap is a red flag for our pipeline before it is a finding about the model.

**Backbone.** ICA-D (design 2) supplies the semantics. Its per-edge interchange semantics, its union-closure proposition and its quotient construction are the only parts of the three designs that give a genuinely optimisation-free, unique object.

**Grafted parts.**
- From CERT-DRASP (design 1): weight-table certificates for selectors and MLPs (with a correction, see 2.1), the compositional local-commutation theorem that makes multi-variable interchange checkable, PARALLEL / BACKUP / DORMANT labelling, and the margin discipline.
- From ECD (design 3): monotone dualisation, giving a certified OR/AND redundancy structure; identifiability reported separately at site, partition and program level; separating-counterfactual design; and per-input regions.
- One new observation ties these together. If resampling uses an independent source per edge, sufficiency is monotone by construction. This removes ECD's assumption A5 and makes the dualisation certificate unconditional in the exact regime.

## 2. Review of the three designs

Scores are 1–10.

| Criterion | CERT-DRASP (1) | ICA-D (2) | ECD (3) |
|---|---|---|---|
| Rigour of faithfulness definition | 8 | 8 | 7 |
| Strength / realism of provable guarantees | 6 | 8 | 7 |
| Implementability (our code, laptop) | 5 | 6 | 6 |
| Redundancy / equivalent mechanisms | 8 | 7 | 9 |
| InterpBench validation plan | 8 | 9 | 8 |
| **Mean** | **7.0** | **7.6** | **7.4** |

### 2.1 CERT-DRASP: flaws and overclaims

1. **F1 box-robust sufficiency is sound but has very low power.**
   - The coordinatewise hull of realisable values of high-dimensional path terms (n×d per term) contains huge off-manifold regions.
   - Interval propagation through softmax and several layers will be loose at d=40–200, so most true programs will come back UNCERTIFIED.
   - It also does not cover zero ablation or OA constants that lie outside the hull, so the claim that it "covers zero, mean, resample and OA" is only partly true.
   - Use: a sufficient condition and a last-resort tool, not the main oracle.
2. **The T2 margin condition is incomplete.**
   - g > 2R + log((N−1)/δ) bounds the attention mass on predicate-false keys.
   - A hardened D-RASP select followed by aggregate is a uniform mean over selected keys. The real head weights true keys non-uniformly unless their logits are also within a tolerance of each other.
   - The certificate therefore also needs a within-true-set spread bound, max − min logit over selected keys ≤ γ. That gives an extra deviation term in the aggregate of order (1 − e^{−γ})·max‖OV(e_u)‖.
   - For case 24 this term is harmless, because all selected values are identical. That is exactly why case 24 is ambiguous at the output level, and the design does not spell this out.
3. **F3+ ("strong", over products of codewords no input realises) is stricter than the abstraction literature requires.** It will reject models that are faithful on realisable inputs. Designs 1 and 2 both say so, but design 1 still puts F3+ into its headline lemma, T4.
4. **T6 relative identifiability is muddled about partitions.** "F3 rules out coarser merges as distinct only if they fail" is not a proof step. Uniqueness of the "finest valid partition" is asserted, not derived. A Nerode-style argument (design 2's Thm 2) gives the coarsest partition. It is unique, and that is the right canonical object.
5. **MARCO over all terms with an IBP oracle is the most expensive combination** and the least likely to finish on 4–7-layer cases.

### 2.2 ICA-D: flaws and overclaims

1. **Prop 1 is correct** (I re-derived it). It needs exactness (ε=0) and an Ω closed under resetting entries to ⊥. Two limits:
   - What it guarantees is inertness of E\E\* for interventions *in Ω*. For Ω_k with small k, that does not imply that the complement can be resampled all at once. Only the full Ω (all σ) gives that, and full Ω cannot be enumerated. It must be certified compositionally (the design 1 T4-style lemma) or sampled.
   - The design partly blurs E\*_k, which is computable, with E\*_full, which is the one that carries the theorem.
2. **Thm 2 (quotient) is stated as a theorem but is a proof sketch.**
   - The well-definedness of mechanisms on classes requires the ~ relation to be defined jointly with downstream classes and over contexts that include patches of V itself.
   - Its computation (S4) uses a sampled probe set, so in practice Q is an estimate unless the probes are exhaustive.
3. **Insufficient attention to the pattern-site requirement.** Prop 3 (selector identifiability via the hardened pattern) is right and important. Its anchoring through θ is an L5 criterion, though. The interchange-level version, patching the attention pattern or k-side QK product from a source input, is what makes the verdict independent of θ. Design 3 has this test; design 2 underuses it.
4. **E\* does not by itself describe redundancy structure.** It is the union of everything relevant, so a duplicated head and a jointly-necessary pair look the same. The dualisation in design 3 is needed to tell them apart.
5. **The self-reported speed issue is real.** A hand-written patched forward did not match HF logits. Every timing figure depends on a verified downstream-only patched forward, which does not exist yet.
6. **Strong points:**
   - The constant-edge observation: pos-only edges at fixed length are mechanism parameters.
   - The case-13 shift / label-map audit.
   - The planted-surgery plan.

### 2.3 ECD: flaws and overclaims

1. **F2 requires sufficiency under every α ∈ {OA, mean, resample, zero} at once.** This conflates ablation semantics instead of fixing one. Zero ablation is off-distribution and arbitrary. Requiring it rejects faithful programs and adds Makelov-type artefacts. It is better to fix one semantics for the claim (per-edge resample) and report the others as diagnostics.
2. **The completeness certificate T2 is correct for monotone f, but the design treats monotonicity (A5) as an empirical hope.** Under OA, mean, zero or joint-source resample, monotonicity can genuinely fail. Under per-edge independent-source resample it holds by construction (Lemma 1 below). The design misses this.
3. **T3, the "collapse lemma", is nearly tautological** (same alignment and value maps give the same predictions). It is a useful organising corollary, but not evidence of identifiability.
4. **The cost leans on the pruner as a generator**: about 70 runs per case, 1–1.5 h, before any exact work. Forced-mask reruns in the dualisation loop make this worse. A direct greedy grow/shrink over the exact oracle is cheaper on |E| ≤ 35.
5. **Strong points:**
   - The identifiability split (site / partition / program).
   - Version-space separating experiments.
   - Per-input regions.
   - Explicit "undecided" handling for margins below float error.

### 2.4 Shared overclaims across all three

- Each design quotes exhaustive certification for "3^9 cases". Only single-edge interchange with value-class deduplication is genuinely exhaustive at that scale. Multi-edge interchange is exhaustive only through a compositional lemma whose preconditions may fail.
- None of the designs separates three things cleanly: the existence of a unique relevant set (E\*, which is unique), the uniqueness of minimal sufficient sets (not unique), and the uniqueness of a rendering (not unique off-domain).

## 3. Formal definitions

### 3.1 Setting

- **Model.** M is the converted InterpBench model. It has no LayerNorm and is deterministic. E001 verified that the conversion is exact up to float tolerance ε_conv.
- **Inputs.** X = V^N with N=9. Scored positions are those that are not None in RASP.
- **Graph.** The exact D-RASP re-parameterisation gives a graph G = (Nodes, E).
  - Senders: wte, wpe, per-head per-v-path OV outputs, and MLP outputs (per input path when split).
  - Receiver slots: q, k, v, mlp-in, unembed.
  - At QK-product granularity, each (q-path, k-path) bilinear term is its own edge into the logits of head (l,h). The attention pattern A_{l,h} is a node.
  - Every receiver input is the sum of its incoming edges, so G reproduces M exactly.
- **Constant edges.** C = {e : val_e(x) is constant on X}. This includes all wpe-only paths and pos×pos QK products. C-edges are mechanism parameters, not variables.

### 3.2 Interventions Ω (fixed a priori, no learned parameters)

- **Intervention map.** An edge-interchange is σ : E×[N] → X ∪ {⊥}. Each (edge, position) gets its own source input, independently.
- **Semantics.** M(x; σ) runs base x. Every (e, i) with σ(e,i) = s delivers val_e(s)[i] to its receiver (path patching). Every (e, i) with σ = ⊥ propagates normally.
- **Output.** Out(x; σ) is the argmax at the scored positions.
- **Families.**
  - Ω_full is all σ. Ω_k is σ with at most k non-⊥ edges.
  - Every Ω_k is closed under resetting entries to ⊥.
  - Setting σ(e,i) = x on base x is identical to ⊥. This "self-source" property is what makes sufficiency monotone (Lemma 1).
- **Excluded from the claim.** OA constants, mean ablation and zero ablation are not part of the faithfulness claim. They are reported only as diagnostics (Miller et al.; Li & Janson).

### 3.3 Alignment class 𝒜_fix (declared before looking at results; finite)

A program variable V is aligned by (cell Π(V), readout ρ_V).

- **Cells.** Each cell is a set of G-nodes or G-edges. Cells are pairwise disjoint, and unaligned sites form Π_⊥.
- **Readouts.** Readouts are anchored and never learned:
  - token / pos: the identity on the one-hot basis;
  - select: the hardened pattern supp_θ(A)_i = {j ≤ i : A_ij ≥ θ·max_j A_ij}. θ is declared and swept.
  - aggregate / project: nearest codeword in the finite codebook {OV_C(e_u)}, computed from the weights, with margin m_V > 0;
  - MLP / element_wise: the exact table on the reachable inputs, optionally matched to a library primitive.
- **Library.** Lib is extended with k==q+c for all c, comparisons, and `always`.
- **What is excluded.** No rotations, RevNets or fitted constants. A tier-1 extension (a rank-≤2 orthogonal projector inside the clean span of the site, fitted on half of X and certified on all of X) is allowed only as a flagged fallback, and its parameters are charged to description length.
- **Why this matters.** This restriction is what makes the claim non-vacuous with respect to Sutter et al. Interventions are whole-site patches on a fixed, model-defined, finite site set. Readouts never define interventions.

### 3.4 Faithfulness levels (refined L1–L5)

All levels are uniform over X (Beckers & Halpern) and exact (ε=0) unless reported as ε-approximate. An ε-approximate report gives the *maximum* error per intervention type and the minimum logit margin (Beckers, Eberhardt & Halpern). The claim tuple is τ = (𝒜_fix, Ω, X, metric, θ).

- **L0 (exact base).** For all x, argmax M(x) = argmax G(x). Float64 error must be below half the minimum margin. Inputs whose margin is below the float error are marked undecided.
- **L1 (behavioural).** For all x ∈ X, P(x) = Out(x).
- **L2 (robust sufficiency).** Keep set T ⊆ E\C. For all x and all σ supported on E\T, Out(x; σ) = Out(x).
  - This is causal-scrubbing-style resampling with an independent source per (edge, position).
  - It is strictly stronger than OA-sufficiency, because it quantifies over every real source rather than one learned point.
- **L3 (necessity and minimality).**
  - (a) Every program cell has a witness (x, σ) in which interchanging it alone changes both P's and M's output.
  - (b) Complement inertness: E \ Π(P) is Ω-inert, meaning that for all x and σ ∈ Ω, Out(x; σ) = Out(x; σ restricted to Π(P)).
  - (c) Per minimal sufficient set: removing any element breaks L2.
- **L4 (interventional; constructive abstraction).**
  - Define ω(σ_P) to set cell(V) to its value on source x'_V, and ⊥ elsewhere. The requirement is: for all x and all multi-variable, multi-source σ_P over realisable sources, Out(x; ω(σ_P)) = P(x; σ_P).
  - This is Geiger et al.'s constructive abstraction, restricted to the Ω-image and evaluated uniformly.
  - Variants: node-level patches (all out-edges of a cell share a source) and path-specific patches (one consumer only).
- **L5 (representational).**
  - (a) For all x and V, ρ_V(Π(V)(x)) = P_V(x), with margin.
  - (b) Clean-run activity: Var_x Π(V)(x) > 0, and Π(V) has a non-zero direct effect on some clean x, with the other cells frozen at clean values. This is the Makelov guard.
  - A cell that is relevant only when another cell is patched is labelled BACKUP. A cell with no clean-run effect at all is labelled DORMANT.
- **L6 (weight certificate, where applicable).** For heads whose q- and k-sides are embedding paths, the summed QK-product table over (q-value, k-value) is computed from the weights. The certificate checks three things:
  - selected cells beat unselected cells by a margin g that exceeds 2R + log((N−1)/δ), where R bounds the omitted products;
  - logit spread within the selected set is ≤ γ;
  - the resulting aggregate deviation is below the downstream decode margin.
  When these hold, the primitive replacement is exact at argmax level on every input, including inputs not in X. MLPs are certified as tables on their reachable inputs.

### 3.5 What "the internal algorithm" means, and when it is unique

Relative to τ, the internal algorithm of M is the pair (E\*, Q).

- **E\*.** The interchange-relevant edge set (Prop. 1). It is unique.
- **Q.** The canonical quotient program on E\*'s nodes (Prop. 3). Each node's realised values are partitioned into the coarsest classes such that the output and all downstream classes are functions of the classes under every Ω intervention. Q is unique up to relabelling.

A D-RASP program P is a faithful *rendering* of the algorithm iff:
- Π(P) covers E\* \ C;
- each P-variable's partition of (x, position) contexts equals Q's partition (≡_part);
- P passes L4 and L5.

Identifiability is reported at four separate levels:
- **Site-identifiable.** Always true for E\*. Usually false for minimal sufficient sets, because of OR-branches.
- **Partition-identifiable.** Q is unique, and the question is whether a primitive rendering of it exists.
- **Rendering-identifiable.** Exactly one Lib primitive per node equals Q's mechanism on the reachable domain *and* off-domain, as checked by L6 weight tables. Otherwise the alias class is reported, together with the off-domain inputs that separate its members.
- **Program-identifiable.** All of the above, plus |S_min| = 1.

## 4. What can be proven

### Assumptions

- **A1 (exact base).** The re-parameterisation is exact. L0 passes with margin.
- **A2 (finite domain).** X is finite and enumerated. Otherwise every "for all x" statement below becomes a Clopper–Pearson bound and is labelled statistical.
- **A3 (no adaptive choices).** 𝒜_fix, Lib, Ω, θ and the metric are fixed before results are inspected.
- **A4 (exactness).** Statements marked "exact" need every compared argmax to have margin > ε_num.

### Lemma 1 (monotonicity of per-edge resample sufficiency)

Define f(T) = 1 iff T satisfies L2. If T satisfies L2 and T ⊆ T′, then T′ satisfies L2.

*Proof.* A σ supported on E\T′ is also supported on E\T. ∎

This holds for per-edge independent sources. For joint-source resample, OA or mean ablation, monotonicity can fail, and the dualisation of Prop 2 then loses its certificate.

### Proposition 1 (unique relevant set; ICA-D Prop 1, verified)

Let Ω be closed under ⊥-reset, and let S ⊆ E be *Ω-inert* iff for all x and σ ∈ Ω, Out(x; σ) = Out(x; σ|_{E\S}). Then:
- the inert sets are closed under subsets and unions;
- the inert family equals P(S\*), where S\* = {e : {e} is inert};
- E\*_Ω := E \ S\* is unique and needs no optimisation.

Moreover:
- (i) Every minimal L2-sufficient set T satisfies T ⊆ E\*_{Ω_full}. If e ∈ T is minimal-necessary, some σ supported on E\(T\{e}) breaks the output, and resetting e in that σ restores it, so e is relevant.
- (ii) core := ∩S_min ⊆ span := ∪S_min ⊆ E\*_full.
- (iii) E\*_{Ω_1} ⊆ E\*_{Ω_2} ⊆ … ⊆ E\*_full. Edges in E\*_{k+1} \ E\*_k are compensating or backup paths. This is the Hydra profile.
- (iv) Redundancy does not make E\* non-unique. If e1 and e2 are each sufficient, both are relevant, because patching both breaks the output and resetting either one restores it.

*Proof.* Union: inertness of S1 and then of S2, applied to σ|_{E\S1} ∈ Ω. Subsets: by direct substitution. (i): stated above. ∎

**Caveats.**
- Exact only (ε=0). With ε>0, union only gives an additive bound ε1+ε2, and E\*_ε may depend on the order of elimination.
- E\*_full quantifies over all multi-edge σ. It is exactly decidable only through Prop 4's compositional route. Otherwise it is sampled.

### Proposition 2 (complete redundancy structure; ECD T2, made unconditional by Lemma 1)

Work on a fixed element set (components, then paths inside them). Let 𝒞 be verified minimal sufficient sets and 𝒦 be verified minimal cuts, where K is a cut iff f(E\K) = 0. Then 𝒞 = S_min iff 𝒦 = Tr(𝒞), the minimal transversals of 𝒞 (monotone dualisation).

When this holds:
- the OR/AND structure of f is proven, not sampled from optimiser runs;
- every element can be labelled sole-sufficient, OR-branch or jointly necessary;
- PARALLEL vs BACKUP for each OR-branch follows from the L5(b) clean-run activity test.

### Proposition 3 (canonical quotient; ICA-D Thm 2, as a proposition with a stated proof obligation)

Fix node-level cells on E\*, in reverse topological order. Define z ~_V z′ on the realised values of node V iff, for every base x and every σ ∈ Ω in which V is set to z or to z′, the output and the ~-classes of every downstream aligned node coincide.

*Claim.*
- (a) Mechanisms are well defined on classes, so Q is L4-faithful on the Ω-reachable domain.
- (b) Every L4-faithful P with the same cells has partitions that refine Q's.
- (c) Q is unique up to relabelling. This is the analogue of Myhill–Nerode minimisation.

*Proof obligation.* Well-definedness when σ also patches V's ancestors has to be written out carefully. Until then, Prop 3 is an exhaustively *checked* property on each case, not a general theorem.

**Selector identifiability (case-24 type).** Let A_{l,h} or the k-side QK product be a site.
- If the head's pattern varies with token repeats, patching the pattern from a source s onto a base x where the selected positions carry different tokens changes the aggregate. So the pattern site is in E\*, and its classes separate "equal-token spread" from "diagonal".
- If the pattern is constant on X, the site is in C, and the selector is rendered as a constant select(pos, pos, B).

So `token==token` vs `index==index` is decided at L4, independently of θ, by a finite computation. L5 (supp_θ) and L6 (the weight table) give two further, independent checks.

### Proposition 4 (local-to-global; CERT T4 restricted to realisable values)

Suppose:
- (a) L5(a) holds on clean inputs;
- (b) local commutation holds: for each aligned node W and every tuple of parent values drawn from the reachable closures Z̄ (computed iteratively in topological order from realisable source values), with Π_⊥ inputs ranging over their realised values, ρ_W(mech_W(·)) = f_W(ρ(parents)), with margin;
- (c) the output depends on sites only through cells plus Π_⊥.

Then P satisfies L4 for all multi-variable, multi-source σ_P over realisable sources. Since σ supported off the cells is covered by Π_⊥ in (b), it also certifies E \ Π(P) inertness for Ω_full.

*Proof.* Induction over the topological order. ∎

- **Cost.** Σ_W ∏ |Z̄_parents|, instead of |X|^{k+1}.
- **When it can fail.** The precondition can fail on models that are faithful only on jointly realisable combinations. In that case report "Ω_1 exhaustive; Ω_{≥2} sampled". Do not report "certified".

### Proposition 5 (weight certificate; CERT T2 with the within-set spread fix)

Suppose a first-layer head satisfies:
- (i) a selection margin g over all (q-value, k-value) cells;
- (ii) a within-selected-set spread ≤ γ;
- (iii) an omitted-product bound R;
- (iv) a downstream decode margin larger than δ·max‖OV‖ + (1 − e^{−γ})·max‖OV‖ + (the Π_⊥ bound).

Then the primitive replacement is argmax-exact on *every* length-N sequence, not only on X.

- **Cost.** O(|V|² + |V|N + N²) per head.
- **Coverage.** This is the only guarantee here that scales to vocab-30 cases and covers off-domain inputs.

### Proposition 6 (value-class reduction)

Patching (e, i) from source s depends only on val_e(s)[i]. So exhaustive Ω_1 checking needs one source per distinct value of each (edge, position), not |X| sources.

For first-layer token paths this is at most |V| per position, i.e. about 19,683 × 9 × 3 ≈ 5×10^5 forwards per edge on vocab-3. Deeper edges have at most as many distinct values as there are prefixes, and usually far fewer, because SIIT-inert nodes are many-to-one.

### What cannot be proven (and the method does not claim)

- That (E\*, Q) is "the" algorithm outside τ: in another basis (Fourier, rotated or distributed features), under another metric, or at other lengths and inputs. This follows from Sutter et al. and Méloux et al.
- That an empty or table-heavy Q means M has no clean algorithm. The algorithm might live outside 𝒜_fix.
- Uniqueness of minimal sufficient sets. They are generally not unique; Prop 2 reports them all.
- Uniqueness of the primitive rendering off the reachable domain, except through L6 tables for first-layer heads. Program-to-program equivalence at other lengths needs separate tooling (C-RASP / Lustre, Jiang et al.), and it is not program-to-model.
- Whether positional mechanisms "use position". At fixed N they are constants.
- Exact results for vocab-30 cases beyond Prop 5. Everything else there is a Clopper–Pearson bound.
- That agreement or disagreement with Tracr is correct or incorrect. SIIT guarantees only node-level IIA on its training alignment (Gupta et al.; Geiger et al. 2112.00826).
- Faithfulness for approximate models (ε>0) in the unique sense. Only ε-reports.

## 5. The method: Interchange-Canonical Certified Decompilation (ICCD)

The method is built on `src/ibdecomp/{convert.py, adapter.py, groundtruth.py, delineate_local.py}`, `scripts/{verify_conversion.py, run_patching.py}`, and the decompiler under `external/decompiling_transformers`.

1. **Exact base and audit (extend verify_conversion.py).**
   - Run L0 in float64 on all of X when |X| ≤ 2×10^6. Otherwise use a 2×10^5 stratified sample and mark the case NONENUM.
   - Record per-input margins and the undecided inputs.
   - Count distinct activations per layer, as the injectivity statistic for Sutter's assumption 2.
   - **Label/shift audit.** Re-derive InterpBench's own accuracy and IIA with its own evaluation code on the same inputs. Match the output-token map and the next-token offset. If case 13 then reaches about 100% against its documented program, the 12% result was an artefact.
2. **Patchable exact graph.**
   - Expose every path term, every QK-product term and every A_{l,h} as an addressable site, in the activation-name grammar already used by the pruner.
   - Implement `run(base_idx, σ)` as a downstream-only patched forward that reads source values from a clean cache.
   - **Gate:** with σ ≡ ⊥ it must reproduce the HF logits to E001 tolerance. Also cross-check 10^4 random σ against a naive full-recompute implementation. No timing or certificate is trusted before this passes.
3. **Clean cache and value classes.**
   - Cache val_e(x)[i] for all sites over X. Use float16 on disk, or store deduplicated values with index maps.
   - Mark C (zero variance).
   - Compute the distinct-value classes per (e, i), with relative tolerance 1e-6 checked against the minimum pairwise distance (Prop 6).
4. **Certifier mode: audit existing decompilations.**
   - Take each E002 program and map it to (Π, ρ).
   - Run L1, L2 (per-edge resample over Ω_1 exhaustively via value classes, plus 10^6 sampled multi-edge σ), L3 witnesses, L4 (Prop 4, else sampled), L5 (with θ ∈ {0.3, 0.5, 0.7, 0.9}) and L6.
   - Output a status per level: PASS, FAIL with counterexample, or UNKNOWN.
   - Flag "OA-only" edges: edges that are sufficient to drop under the OA constant but not under resample. These measure information leaking through the OA constants.
5. **Relevant set E\* (Prop 1).**
   - Compute E\*_1 exhaustively over value classes.
   - Compute E\*_2, ordering context edges by E002 kept status so that pruned edges are tested where kept edges are interchanged.
   - Estimate E\*_rand with 2×10^5 random σ that patch each other edge with probability p ∈ {0.1, 0.3}.
   - Report the chain, with a Clopper–Pearson bound for every edge declared inert by sampling.
   - Run in parallel over cores (edges are independent).
6. **Redundancy structure (Prop 2).**
   - On component-level elements inside E\* (≤35), seed 𝒞 with E002 kept sets and minimise each greedily with the exact L2 oracle.
   - Dualise: compute Tr(𝒞) and check f(E\K) for every K. A K that passes reveals a new term: greedy-shrink E\K and add it.
   - Iterate to 𝒦 = Tr(𝒞), with caps of 50 iterations or 20 terms, and report "incomplete" when a cap is hit.
   - Repeat at path / QK-product level inside span.
   - Label every element (sole / OR / joint) and, via L5(b), PARALLEL / BACKUP / DORMANT.
   - Optional: repeat per input and cluster by DNF signature into regions R_j (Pîslar et al.).
7. **Canonical quotient Q (Prop 3).**
   - In reverse topological order, compute each node's classes from signatures over a probe set. The probe set is exhaustive when |X|·|Z_V| ≤ 10^8. Otherwise use 512 bases × 8 contexts, marked sampled.
   - Build mechanism tables on classes over the reachable parent tuples.
   - Check exhaustively that the classes are well defined (the Prop 3 obligation).
8. **Rendering and alias classes.** For each Q node, enumerate *all* Lib primitives that are extensionally equal to Q's mechanism on the reachable domain (ε=0, with margin). The 0.9× acceptance threshold is gone.
   - **Heads:**
     - a constant pattern is rendered as select(pos, pos, B);
     - otherwise fit the predicate on (q-class, k-class);
     - run L6 for first-layer heads, so that off-domain aliases are resolved by weights.
   - **MLPs:** convert_mlp primitives, or the exact table flagged "uninterpreted". Never round.
   - **Aliases:** keep every alias together with its separating off-domain inputs.
9. **Separating experiments (ECD stage 5).**
   - For alias pairs and alternative minimal sets, construct inputs or k-side / q-side path patches that split them. Examples: repeated-token inputs, or patching only the key-side token path.
   - Choose greedily to halve the version space, and run on M.
   - Off-D probes only discriminate. Survivors must still pass L5 on D.
10. **Final certificate.**
    - Re-run L0–L6 on the chosen representative. The tie-break is declared: fewest cells, then description length including any tier-1 parameters, then largest margin.
    - Write `certificate.json` with τ, E\*_k, C, the DNF and completeness flag, Q partitions, alias classes, worst-case errors per intervention type, the sampled-vs-exhaustive status of each claim, |𝒜_fix|, and the node projection for `groundtruth.compare`.
11. **Tier-1 fallback (flagged).** Use it only if a node's classes form a product that no anchored readout expresses.
    - First try the MLP split per input path.
    - Otherwise fit a rank-≤2 projector inside the clean span ∩ the downstream read rowspace, on half of X, and certify on all of X.
    - Run the same fit on a random-init model as a control.

## 6. Experiments (in order)

**X1. Conversion and label audit (cases 13, 24).**
- Reproduce InterpBench's own reported metrics with its evaluator.
- *Success:* L0 passes on all of X, and we either reproduce 100% for case 13 (artefact found and fixed) or document an exact, reproducible discrepancy.
- Nothing downstream is interpreted before this passes.

**X2. Certifier on existing E002 decompilations of cases 24 and 13 (steps 2–4).**
- **Case 24:**
  - L6 tables for all four QK products (tok×tok, tok×pos, pos×tok, pos×pos) of the kept head;
  - L5 on repeated-token inputs;
  - k-side token-path interchange (Prop 3);
  - whether the head's pattern site is in C or in E\*;
  - whether the H6 no-attention unigram program passes L2 with the head dropped.
- **Case 13:**
  - L6 on the two pos×pos selectors: are they constants, and which offsets;
  - L4 on a1 and a2;
  - the documented Tracr program as a wrong-spec control. It must FAIL, with a counterexample, unless X1 resolves it.
- *Success:* a θ-robust selector verdict for case 24 (pos-constant, token-equality, or a mixed table), agreeing across L4, L5 and L6, plus a per-level PASS/FAIL table for both E002 programs with explicit counterexamples.
- *Calibration:* run L4 by brute-force pairwise interchange on case 24 (~3.9×10^8 forwards for one or two cells, overnight) and confirm that it agrees with Prop 4's verdict.

**X3. Positive control: Tracr-compiled weights.**
- Compile the Tracr programs for cases 24 and 13 (and the other E002 cases), convert, and run steps 2–10.
- *Success:* E\* projects onto Tracr's circuit, Q's partitions equal Tracr's variable value sets, the case-24 selector is rendered as constant select(pos, pos, diag), and the case is program-identifiable.
- Any failure here is a method bug.

**X4. Planted mechanisms on real SIIT weights.**
- (a) Copy the circuit head into an inert slot and halve both W_O. The known DNF is {A} ∨ {A′}, with both PARALLEL.
- (b) A gated backup copy: expected in E\*_2 \ E\*_1, labelled BACKUP.
- (c) Half-scale OV split across two heads: expected {A1 ∧ A2}.
- (d) Case 24's head QK edited to pure pos-diagonal, and separately to pure token-equality, with behaviour kept identical.
- *Success:* exact recovery of every planted DNF with a completeness certificate. Correct (d) classification at all θ. Plain OA + L0 shown to return one arbitrary branch on (a).

**X5. Certified, redundancy-aware pruning on all enumerable E002 cases (24, 13, 8, 19, 53, 2, 7, 14, 44, 63, 103) (steps 5–6).**
- *Success:*
  - E\*_1 node projection reaches F1 ≥ 0.9 against `groundtruth.gt_nodes` on converged cases (the IIT prediction);
  - OA-only edges are quantified;
  - the dualisation completes on at least 80% of cases;
  - E\* is stable across sampling seeds.

**X6. Full method (steps 7–10) on the same cases.**
- *Success:*
  - Q is exhaustively well defined on all vocab-3 cases;
  - fraction of cases at each identifiability level is reported;
  - every alias class comes with separating experiments;
  - L4 certified via Prop 4 or explicitly downgraded to sampled.

**X7. Non-vacuity controls (Sutter).**
- Run on random-init and weight-shuffled models, permuted alignments, and wrong-case programs.
- *Success:* zero certified passes, and random-init models produce large, table-heavy Q with high description length.
- Report |𝒜_fix| next to the results.
- If a tier-1 fallback was used anywhere, its held-out IIA on random-init models bounds how much tier 1 alone can explain.

**X8. Ablation-semantics invariance and margin sensitivity.**
- Compare E\* against OA, mean and zero-ablation circuits. Prediction: the differences are concentrated on C (pos-only) edges.
- Sweep θ, the deduplication tolerance and the decode margins.
- *Success:* identifiability flags do not change within the declared ranges, or the flips are reported as non-robust verdicts (Palumbo et al.).

**X9. Generalisation and scale.**
- Fit on D, then verify on X\D.
- For vocab-30 cases, use Prop 5 for first-layer heads plus Clopper–Pearson bounds elsewhere.
- Optional: compare compact-proof cost against brute force for one or two cases (Gross et al.).

**Cost (estimated; nothing is measured until the step-2 gate passes).**

| Item | Estimate |
|---|---|
| Steps 1–4, vocab-3 | under 1 h per case |
| E\*_1 via value classes | ~5×10^5 forwards per edge → seconds to a minute per edge at ~2×10^4 seq/s (as measured under load); 100–200 edges → 1–3 h, parallelisable |
| Dualisation | tens of exact L2 checks |
| Q | minutes to 1 h |
| Total, enumerable cases | roughly 2–5 h each → ~2 days of laptop time for 11 cases |
| Brute-force calibration | overnight per cell; use only in X2 |

## 7. Risks and open problems

1. **Exactness is fragile.** SIIT models with less than 100% IIA put us in the ε>0 regime. There Prop 1's uniqueness and Prop 2's certificate degrade to bounds, and E\*_ε can depend on the order of elimination. Mitigation: report E\* at several ε, and report how stable the elimination order is.
2. **Off-manifold contexts.** Per-edge independent sources create combinations that no single input realises. E\*_full may then include edges that matter only in odd combinations (Makelov et al.). Mitigation: report the E\*_k chain and the L5(b) activity labels, and make claims at E\*_1 by default.
3. **Prop 4's preconditions may fail** on genuinely faithful models, leaving multi-edge L4 as a statistical result only.
4. **Prop 3 is not yet a proved theorem.** The well-definedness proof with ancestor patches still has to be written out. In the meantime it is checked case by case.
5. **Interpretable and faithful can come apart.** Q is always faithful but may be a pile of tables, especially for MLPs. Lookup-table MLPs are identified but not explained.
6. **Fixed length.** Positional mechanisms collapse into constants. "Uses position" cannot be tested, and InterpBench has no variable-length inputs.
7. **The output metric drives everything.** Argmax hides sub-threshold effects, while logit tolerance makes nearly everything relevant. The metric is declared, never tuned.
8. **Basis restriction.** Mechanisms in Fourier or distributed bases appear as tables or require tier 1, which brings back part of Sutter's dilemma. That part is mitigated by rank, clean-span, held-out and random-init controls, not eliminated.
9. **Engineering.** No verified patched forward exists yet. The E002 sweep competes for the CPU. Cache memory is about 3 GB at d=40 if values are not deduplicated.
10. **Ground-truth ceiling.** InterpBench certifies only node-level alignment. Selector- and value-level validation rests on X3 (Tracr) and X4 (planted surgeries).
11. **Scope.** Bidirectional, regression and ioi cases are out of scope, as are lengths other than 9.
12. **Open research questions:**
    - A non-sampled, polynomial certificate for E\*_full in deeper layers.
    - Extending L6 weight certificates beyond the first layer (tables over realisable upstream classes).
    - A principled description-length trade-off for tier-1 maps.
    - Whether perturbation-geometry criteria (Lžičař 2026) can break the remaining alias classes without leaving τ.

## 8. References (verified)

- Huang, Bakalova, Bhattamishra, Merrill, Hahn (2026). Discovering Interpretable Algorithms by Decompiling Transformers to RASP. https://arxiv.org/abs/2602.08857
- Gupta, Arcuschin, Kwa, Garriga-Alonso (2024). InterpBench. https://arxiv.org/abs/2407.14494
- Geiger et al. (2023/2025). Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability. https://arxiv.org/abs/2301.04709
- Sutter, Minder, Hofmann, Pimentel (2025). The Non-Linear Representation Dilemma. https://arxiv.org/abs/2507.08802
- Méloux, Maniu, Portet, Peyrard (2025). Everything, Everywhere, All at Once: Is Mechanistic Interpretability Identifiable? https://arxiv.org/abs/2502.20914
- Beckers, Halpern (2019). Abstracting Causal Models. https://arxiv.org/abs/1812.03789
- Beckers, Eberhardt, Halpern (2019). Approximate Causal Abstraction. https://arxiv.org/abs/1906.11583
- Rubenstein et al. (2017). Causal Consistency of Structural Equation Models. https://arxiv.org/abs/1707.00819
- Geiger et al. (2021). Inducing Causal Structure for Interpretable Neural Networks. https://arxiv.org/abs/2112.00826
- Geiger, Wu, Potts, Icard, Goodman (2023/2024). Distributed Alignment Search. https://arxiv.org/abs/2303.02536
- Makelov, Lange, Nanda (2023). Is This the Subspace You Are Looking for? https://arxiv.org/abs/2311.17030
- Miller, Chughtai, Saunders (2024). Transformer Circuit Faithfulness Metrics are not Robust. https://arxiv.org/abs/2407.08734
- Li, Janson (2024). Optimal Ablation for Interpretability. https://arxiv.org/abs/2409.09951
- Zhang, Nanda (2023). Towards Best Practices of Activation Patching. https://arxiv.org/abs/2309.16042
- Wang et al. (2022). Interpretability in the Wild (IOI). https://arxiv.org/abs/2211.00593
- McGrath et al. (2023). The Hydra Effect. https://arxiv.org/abs/2307.15771
- Pîslar, Magliacane, Geiger (2025). Combining Causal Models for More Accurate Abstractions of Neural Networks. https://arxiv.org/abs/2503.11429
- Zhong, Liu, Tegmark, Andreas (2023). The Clock and the Pizza. https://arxiv.org/abs/2306.17844
- Nanda et al. (2023). Progress Measures for Grokking. https://arxiv.org/abs/2301.05217
- Gross et al. (2024). Compact Proofs of Model Performance via Mechanistic Interpretability. https://arxiv.org/abs/2406.11779
- Wu, Jaburi, Drori, Gross (2024). Towards a Unified and Verified Understanding of Group-Operation Networks. https://arxiv.org/abs/2410.07476
- Yip, Agrawal, Chan, Gross (2024). Modular Addition without Black-Boxes. https://arxiv.org/abs/2412.03773
- Palumbo et al. (2024). Validating Mechanistic Interpretations: An Axiomatic Approach. https://arxiv.org/abs/2407.13594
- Redwood Research (2022). Causal Scrubbing. https://www.lesswrong.com/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing
- Hadad, Katz, Bassan (2026). Formal Mechanistic Interpretability: Automated Circuit Discovery with Provable Guarantees. https://arxiv.org/abs/2602.16823
- Shi et al. (2024). Hypothesis Testing the Circuit Hypothesis in LLMs. https://arxiv.org/abs/2410.13032
- Lu, Schmidt, Zhao (2026). Do Transformers Learn What Theory Predicts? https://proceedings.kr.org/2026/95/kr2026-0095-lu-et-al.pdf
- Lžičař (2026). Same Function, Different Mechanism. https://arxiv.org/abs/2611.01328
- Friedman, Wettig, Chen (2023). Learning Transformer Programs. https://arxiv.org/abs/2306.01128
- Jiang, Hague, Rümmer, Lin (2026). Synthesis and Verification of Transformer Programs. https://www.ijcai.org/proceedings/2026/434
- Lindner et al. (2023). Tracr. https://arxiv.org/abs/2301.05062
- Thurnherr, Riesen (2024). Neural Decompiling of Tracr Transformers. https://arxiv.org/abs/2410.00061
- Thurnherr, Scheurer (2024). TracrBench. https://arxiv.org/abs/2409.13714
- Mueller et al. (2025). MIB: A Mechanistic Interpretability Benchmark. https://arxiv.org/abs/2504.13151
- Conmy et al. (2023). Towards Automated Circuit Discovery (ACDC). https://arxiv.org/abs/2304.14997
- Zhou et al. (2023). What Algorithms can Transformers Learn? https://arxiv.org/abs/2310.16028
- Yang, Chiang (2024). Counting Like Transformers (C-RASP). https://arxiv.org/abs/2404.04393
- Shaw et al. (2024). ALTA. https://arxiv.org/abs/2410.18077