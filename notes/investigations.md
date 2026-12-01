# Investigations

## GOAL (set 2026-11-29)
Given a transformer and a RASP decompilation method: (A) can we *prove* the decompiled program is a faithful
representation of the model's internal algorithm — not merely behaviourally similar? (B) can we construct a
decompilation method that, by construction, recovers the faithful internal algorithm?

**Formal target (refined 2026-11-29).** "Everything the model depends on, nothing else; must survive interventions."
Setup: finite input set X; edges E = paths of the exact D-RASP rewrite; M(x) = per-position argmax; interchange
intervention σ: chosen edges e take their value on donor input σ(e) (no learned constants); M(x;σ). Program P with
variables V_P and alignment τ: v ↦ τ(v) ⊆ E (disjoint); P(x), P(x;σ_P).
- (G1) behaviour: ∀x∈X: P(x) = M(x).
- (G2) interventional faithfulness (causal abstraction): ∀x, ∀σ_P: P(x;σ_P) = M(x; τ(σ_P)).
- (G3) completeness — nothing outside matters, even jointly: ∀x, ∀σ_P, ∀σ' supported on E∖τ(V_P):
       M(x; τ(σ_P) ∪ σ') = P(x;σ_P).   (catches hidden backup routes, e.g. pa)
- (G4) minimality — no useless parts: ∀v∈V_P ∃x,x': P(x; v←v(x')) ≠ P(x), and no smaller program meets G1–G3.
       (catches L0H3-type extras)
Compact edge-level form: E* = {e : ∃x,σ: M(x;σ) ≠ M(x; σ with e unswapped)}; target τ(V_P) = E*. Under interchange
semantics, exact matching and finite X, E* is unique (design doc Prop 1); redundant routes ∈ E*, useless heads ∉ E*.
Note the tension resolved: "no redundant things" = no USELESS parts (G4), NOT "only one route" — genuine backup
routes must be shown (as OR), else G2/G3 fail.
Relativity: claims hold w.r.t. X, intervention class (interchange, real-input donors), edge basis (D-RASP paths),
argmax metric. Exhaustive for single/pair edge interventions; larger joint interventions sampled and labelled.
**Operational target (decided 2026-11-29 after E006):** NOT 100% / all-combinations. Hard structural requirements at
the single-edge level: completeness (every edge whose single interchange can change an answer is in the program) and
minimality (no edge whose single interchange never matters) — i.e. τ(V_P) = E*_1. Approximate faithfulness for G1/G2:
agreement >= 1-ε (default ε = 0.1, as Huang et al.), worst-case and mean reported. Joint interventions (E*_2, E*_full)
sampled and reported, not required: requiring them pulls in dormant pathways (E006: L0H3 relevant only in joint
contexts) and is exponential.
**Relevance tolerance (added 2026-11-30 after S1/S2 on case 2):** "relevant = flips ANY answer" is too strict on real
weights: in case 2 (reverse), 14/16 heads flip some answer under single swaps, but 13 of them on only 0.02-0.4% of
inputs (even SIIT-inert heads tip near-boundary inputs). Strict E*_1 would put nearly every head in the program.
Define relevance with a minimum effect size: e ∈ E*_1(δ) iff its single swap changes answers on > δ of
(input, donor) pairs; default δ chosen consistent with the 90% agreement tolerance (e.g. δ = 1%), with the
per-edge effect sizes reported so the choice is visible. Completeness/minimality are then w.r.t. E*_1(δ), and the
summed effect of all excluded edges must stay within the global tolerance (checked jointly, not just per edge).

**Faithfulness hierarchy** (program P vs model M, alignment τ: program variables → model paths):
L1 behavioural (same outputs on distribution) · L2 sufficiency (kept parts + constants reproduce M; current
decompiler) · L3 necessity/minimality (every kept part is used; removing breaks M) · L4 interventional / causal
abstraction (interchange on every program variable ↔ τ-aligned intervention in M gives P-predicted outputs) ·
L5 representational (each program variable's value — attention pattern, aggregate — present per input in τ's
activations). "Internal algorithm" = L4 + L5 (Geiger et al. causal abstraction); L1 = abstraction with no interventions.

**Why (A) is tractable here:** D-RASP step 1 is an *exact* reparameterisation (Thm 3.2; exact for our conversion),
so faithfulness can only be lost at pruning and primitive replacement — finite, local edits. InterpBench input
spaces are small (e.g. 3^9 = 19,683) → L1–L3 provable by exhaustive enumeration; L4 over input pairs (~4e8)
feasible for tiny models; larger vocabularies → [DEFERRED 2026-11-29] statistical certificates or bound propagation (cf. Gross et al.
2024, compact proofs). Not provable in principle: uniqueness under genuine redundancy; and "the true algorithm"
is relative to the variable ontology (D-RASP basis; distributed/rotated encodings need DAS-style alignment).

**Faithful-by-construction decompiler (B) — design sketch:** keep exact reparameterisation; then
1. worst-case (certified) path pruning instead of average-KL optimal ablation;
2. redundancy-aware search: sole-sufficiency / joint-necessity per path set → explicit OR-branches, no
   sparsity tie-breaking between equivalent mechanisms;
3. exact primitive matching (selector pattern / unembedding argmax reproduced on every input);
4. built-in interchange validation of every named program variable (refine split/merge on failure);
5. emit a certificate (which levels proven exhaustively; where redundancy is). [statistical variant deferred]
Validate on InterpBench: should recover Tracr structure where SIIT forced it, and *report* deviations (cases 24, 13).

**Design workflow output (2026-11-29):** full write-up in `notes/faithful_decompilation_design.md` (3 independent
designs scored by a judge, synthesized into **ICCD — Interchange-Canonical Certified Decompilation**; 38 verified refs
added to `references.md`). Core ideas: fix the alignment class (D-RASP path / QK-product / attention-pattern sites)
and intervention family (per-edge *interchange* = resample from real inputs, no learned constants) a priori;
then (Prop 1) the interchange-relevant edge set E* is UNIQUE and needs no optimisation — redundancy cannot make it
non-unique; (Prop 2) the full OR/AND redundancy structure is certifiable by monotone dualisation (per-edge
independent resampling makes sufficiency monotone); (Prop 3, checked per case) a canonical coarsest "quotient"
program Q exists (Myhill–Nerode-like); remaining non-uniqueness = primitive *rendering* aliases and choice among
minimal sufficient sets → reported as equivalence classes + separating experiments. Experiments X1–X9 in that doc
(X1 label audit of case 13; X2 certifier on E002 programs 24/13; X3 Tracr-compiled positive control; X4 planted
redundancy surgeries; X5 certified pruning on all E002 cases vs ground truth; X6 full method; X7 Sutter non-vacuity
controls on random-init models; X8 ablation-semantics invariance; X9 generalisation / vocab-30 via weight certificates).
Caveat flagged by the judge for case 13: the increasing/decreasing swap COULD be an output-class-order artefact
(X1); but the previous-token tie-break cannot be produced by any label permutation, so the deviation is real.

**Planned evaluation X10 (added 2026-11-29, Nathan): re-run on the original paper's models.** After the certified
decompiler exists, evaluate it on Huang et al.'s 48 released models (`external/decompiling_transformers/share/saved_models`:
algorithmic — sort, count, unique/bigram/reverse copy, (bin_)majority(_interleave), parity, addition, repeat_copy;
formal languages — Tomita 1-7, Dyck D2/D3/D4/D12, aastar, aaaastar, ababstar, abcde, ab_d_bc, 012_0_2).
Differences from InterpBench: no ground truth (compare with the paper's reported programs); CONVENTIONAL training (no
SIIT) → natural backup routes possible → natural test of Result 2 (run redundancy scan, then check whether the original
programs hide backups); LayerNorm present (rewrite relies on the linear-LN approximation; measure its error); VARIABLE
length (train <= 50, test to 150) → Result-3-type ambiguities (length→index vs fixed pattern) become distinguishable;
larger (d up to 256, up to 4 layers) → inputs not enumerable. How to extend guarantees to non-enumerable domains is
DEFERRED (Nathan, 2026-11-29): keep the objective as stated (G1-G4, single-swap structure, >= 90% tolerance with numbers
reported) and improve the decompiler first; no statistical-certificate design until a method exists. Success: on each model, report original vs certified program (lines, faithfulness levels, single-swap
completeness/minimality, intervention-prediction agreement), and whether any original program omits a relevant edge.

**Roadmap:** E003 faithfulness certifier (score existing decompilations at L1–L5; first use = H7 on case 24) →
E004 certified + redundancy-aware pruning vs original decompiler → E005 exact primitives + built-in interchange
validation (closes the loop).

Open threads / questions, larger than a single experiment. Link to hypotheses (H#) and experiments (E###).

## I1 — Can the RASP decompiler be applied to InterpBench SIIT models? (active)
Goal: run the Huang et al. decompilation pipeline on InterpBench semi-synthetic transformers and see
which compile to easily readable D-RASP. Tests H1, H3, H4, H5.
Sub-questions:
- What architectures do InterpBench models have (LN? pos-emb? output head)? Compatible with decompiler?
- How to adapt the decompiler's data/task interface to Tracr task inputs (BOS token, vocab, per-position labels)?
- How to score readability: line count, fraction of ops matched by primitives, match accuracy.
- How to compare to ground truth: Tracr RASP source in InterpBench `cases/`.

## I2 — InterpBench case 13 model ≠ its documented circuit  [RESOLVED 2026-11-29, see E002 interim]
E001 found the SIIT model for case 13 has 11% accuracy vs its RASP program (compare token with *next*), while the
compiled tracr model matches RASP. Hypothesis: the model compares with the *previous* token (maybe trained from an
older version of the case). Test: (a) direct behavioural check of the "previous token" hypothesis; (b) decompile
and see whether the recovered select is `k==q-1` (previous) rather than `k==q+1`.

**Update 2026-11-29 (exhaustive behavioural check, all 3^9 inputs):** no single neighbour comparison explains the model.
Best per-position fit is `cmp(x[i+1], x[i])` (documented comparison with increasing/decreasing *swapped*) at 78%,
runner-up `cmp(x[i-1], x[i])` at 70%; documented `cmp(x[i], x[i+1])` only 12%. Position 0 and 8 are fit at ~84%.
So the published SIIT model for case 13 implements neither its documented circuit nor a clean variant — it looks
like a mixture of next/previous comparisons. (Caveat to rule out: output-class ordering. Our mapping uses tracr's sorted
output basis ['constant','decreasing','increasing'], which gives 100% on every other case, so a mapping error is
unlikely.) Decompilation of case 13 is in E002 — see whether the program needs both k==q+1 and k==q-1 selectors.

## I3 — Which of several behaviourally-equivalent algorithms does the model actually use? (KEY QUESTION)
Behavioural (input/output) data cannot distinguish programs that agree on the training distribution; the
decompiler's causal test is *sufficiency under optimal (constant) ablation* + sparsity, so among equivalent
mechanisms it returns the cheapest, not necessarily the used one. Identification needs internal evidence.
Research question: when does the decompiled program coincide with the interventionally-identified algorithm,
and when does it pick a non-used equivalent? InterpBench supplies one strong candidate (Tracr) per case.
Plan:
1. **Candidate set per case:** Tracr program; decompiled program; other Pareto-frontier / other-λ / other-seed
   decompilations (different runs may land on different equivalents — informative in itself); hand-written
   alternatives (e.g. case 24: select-by-index vs select-by-token vs both).
2. **Internal predictions per candidate:** attention patterns, which input paths each head needs, how named
   intermediate variables respond to counterfactual inputs.
3. **Discriminator battery (cheap → strong):**
   a. attention-pattern agreement (candidate-predicted vs actual), no intervention;
   b. path necessity: ablate individual q/k/v input paths of a head (mean / resample) — this is **H7**;
   c. interchange interventions / causal abstraction per candidate (IIA), including *inside* heads (q/k paths),
      the level SIIT left unconstrained; DAS if variables are distributed;
   d. component-level off-distribution probes (e.g. query gets pos-embedding of another position);
   e. redundancy accounting: fraction of effect through each candidate's paths (path-specific effects).
4. **Outcomes:** unique survivor (identified) / several (redundant or non-identifiable with these
   interventions — cf. Méloux et al. 2025, "Everything, Everywhere, All at Once: Is Mechanistic
   Interpretability Identifiable?") / none (model does something else — likely case 13).
First experiment: H7 on case 24 (after E002).

## I4 — Decompile a known circuit in a real language model (proposed 2026-11-30)
Goal: extend beyond toy/semi-synthetic models and show interventions on the decompiled program match interventions on
the real circuit. Candidate: induction circuit in GPT-2 small (Elhage et al. 2021; Olsson et al. 2022): previous-token
head + several induction heads (commonly reported L4H11; L5H1, L5H5, L6H9, L7H2, L7H10 — to verify by measurement).
Finite domain for exhaustive checks: repeated sequences over ~10 single-token words, first half length 4-5
(1e4-1e5 inputs). Ties in: natural redundancy test of Result 2 (multiple induction heads); real-model test of
selective LayerNorm (GPT-2 has LN everywhere); GPT-2 is the decompiler's native format (no conversion).
Plan: (1) measure circuit + redundancy scan on the domain; (2) per-LN exhaustive linearisation check; (3) decompile
with our decompiler + speedups (depends on S1-S3; GPT-2 small = 144 heads, d 768 → CPU cost is the main risk);
(4) compare program vs model under head ablations / swaps (G2/G3 agreement rate).
Alternatives: IOI in GPT-2 small (Wang et al. 2022; larger), greater-than (Hanna et al. 2023; MLP-heavy), InterpBench's
SIIT IOI model (bridge case with ground truth).

## I5 — Intervention consistency: does perturbing the program predict perturbing the network? (MAIN CLAIM, planned 2026-11-30)
Claim to demonstrate: for our programs, an intervention on a program variable and the same intervention on the real
network give the same answers (G2/G3); for the original decompiler's programs this can fail (Result 2 predicts it
fails under redundancy). Test first on toy networks, then GPT-2 induction.
**Program semantics for the test (level A, head level):** a program = the set of heads it keeps; every dropped head is
replaced by a constant (its mean output; the decompiler uses a learned constant). Intervention family: for every head h,
(i) swap h's output with its value on a donor input, (ii) ablate h; plus sampled pairs. Program prediction: if h is
kept, apply the same swap inside the program; if h is dropped, the program predicts NO change. Metric: share of
(input, donor) pairs on which program and network give the same answers, per intervention and overall.
**Programs compared:** (a) heads kept by the ORIGINAL decompiler (E002/E004/E007 runs); (b) OUR head set = E*_1(δ)
from `relevance.py` (δ = 1%), i.e. the original repaired by adding missing relevant heads and dropping irrelevant ones.
**Level B (started 2026-11-30):** the program is the decompiler's ACTUAL pruned path-level graph with its own learned
constants (stage-3 PruningModelWithHooksForQK + oa_vecs) — what the readable D-RASP code is written from; v2 adds the
named primitives. Intervention: swap network head h with its value on a donor input; in the program, swap every
program activation flowing out of head h (names `attn_output-l-h-*`) with the program's own value on the donor input;
if no program path passes through h, the program predicts no change. Metric as E010/E011. Fairer to the original
method than level A (its own constants, not means).
**Level A result (E010):** natural models — near-perfect consistency under swaps for compact programs (24, 13, 14, 2);
redundant/planted — original fails (13%), ours 80% with context-dependence gap; δ-only selection can break G1 (19n).
Next: closure-built programs (E011).
**Toy targets:** planted pa/pc (known answer), case 24, 13, 14, 7, 19, 103, 2. **GPT-2:** head set from R1 vs E*_1(δ);
the original decompiler's GPT-2 program needs a full pruning search (CPU days; MPS slower) → compute is the blocker.

## Backlog
- Compare decompilation as circuit discovery vs ACDC / EAP on InterpBench ground truth (H3).
- Does the decompiler recover programs from non-SIIT (plain-trained) models on the same tasks?

**I5 level B v2 (planned 2026-11-30, E013).** Same intervention test on the readable D-RASP program (primitives), at head
level (comparable with v1) and at the level of individual program variables (aggregate lines and MLP tables) with the
matching path component swapped in the network.

## GOAL — restated 2026-11-30 (after E012/E013; supersedes the wording above, same objective level D0)
Given a network N and finite domain X, output a D-RASP program P **and an explicit alignment τ** mapping each program
variable to the set of network paths it stands for, such that:
1. **G1 behaviour:** P(x) = N(x) on ≥ 90% of X (exact figure reported).
2. **G2 line-level intervention consistency:** for every variable v and donor x′, swapping v in P and swapping τ(v) in N
   give the same answer on ≥ 90% of (x, x′) (worst and mean reported). Head swaps = swapping all variables through the head.
   (E012/E013: same answers do not imply this.)
3. **Path-aware alignment:** τ(v) is the path set the network actually uses, chosen by path-level swap relevance; if the
   network uses several copies of the information jointly, τ(v) contains all of them. (E013, H10.)
4. **G3 completeness:** every path whose single swap changes > δ = 1% of answers is covered; genuine backups appear as
   alternatives ("A or B"). (E004, E012 dedupe backup.)
5. **G4 nothing spurious:** every variable's swap changes some network answer; repairs chosen by program-side
   interventions (remove a leak vs add a hidden backup's partners). (E012.)
6. **Size honesty:** report the size-vs-intervention-consistency curve when faithfulness needs much of the network (H8).
Claims are relative to X, swap interventions and the RASP path basis (Result 3).
Construction plan (by construction, not post hoc): exact rewrite → path-level swap relevance (extend relevance.py from
heads to paths) → build P from relevant paths with τ, grouping redundant copies → primitives accepted only if the line
still passes G2 → closure / repair loop with program-side tests → certificate (all figures).

**Goal addendum (2026-11-30, Nathan): self-contained programs.** A finished program must not need side inputs from the
network. A frozen LayerNorm scale (E009) is allowed only as a reported fallback, counted as a failure of
self-containment. Normalisation must be written as program lines, e.g. `s = norm_scale(v)` with v a variable the program
itself computes (E015).

**Goal addendum (2026-11-30, Nathan): twin-level robustness to multiple interventions.** In addition to single swaps
(G2 as stated), report and require robustness to simultaneous swaps:
(a) exact agreement over all pairs (and triples where feasible) of components;
(b) random intervention sets of any size, with a statistical guarantee: with probability ≥ 1 − ε a random intervention
    agrees, at 99% confidence (Clopper-Pearson), for a stated sampling distribution over sets and donors;
(c) an agreement-vs-number-of-swaps curve.

Exhaustive agreement under all combinations is reachable only by programs close to the whole network (E006, E011, H8),
so (b) is the twin claim and (c) shows the size / robustness trade-off. This revisits the earlier deferral of
statistical guarantees, for multi-swaps specifically.

**Goal addendum (2026-12-01, Nathan): editable like real code.** Replacing a program line's function (e.g. a select op
k==q-1 → k==q-2, a projection copy → succ) must predict the network under the equivalent edit (the aligned component's
computation replaced by the new function), within a stated margin. This reduces largely to value interventions on the
downstream lines (E016-E), plus the cross-position value combinations a new function produces. Tested by E016-F.
**Goal addendum (2026-12-01, Nathan): full code-editor mode.** Swap, delete and add lines; each edit must predict the
network under the equivalent edit within a stated margin.
- Swap: replace a line's primitive ↔ impose the new function on the aligned component (E016-F).
- Delete: an output line ↔ subtract its path's direct contribution (exact); an intermediate line ↔ set the aligned
  path to its average value, the line's default (E016-G).
- Add: compile the new line into an inert head's weights using the program variables' network representations (local
  D-RASP → weights compilation), then compare (E016-H).

Report per-position and whole-sequence agreement. Edits that make a head read the start token need defined sink
semantics.

## GOAL — consolidated 2026-12-01 (supersedes the addenda above; Nathan)
Given a network and a finite domain, produce a readable, self-contained D-RASP program plus an alignment (each line →
the network paths it stands for) such that the program can stand in for the network under everything one does to
code:
1. **Same answers** (≥ 90%, exact figures reported).
2. **Program-level intervention consistency, in any combination**: interventions on program variables (real-value
   swaps; any legal value of the line's type; the line's default / average) give the same answers as the
   corresponding interventions on the aligned network paths. Combinations carry a stated statistical bound (E016-A2,
   E, C).
3. **Editable like code**: swapping, deleting or adding lines predicts the equivalently edited network (E016-F/G/H).
4. **Structurally honest**: complete (all relevant paths, backups included), nothing spurious, path-aware alignment
   (E012-E014).
5. **Readable**: context-free lines (D15), named primitives, size reported, self-contained LayerNorm handling (D16).

**Not required, reported as diagnostics:** arbitrary low-level intervention combinations not aligned to program
variables (only the network itself satisfies these; E016-A on dedupe), values the program cannot express, sub-line
granularity, out-of-domain inputs.
**If no compact program satisfies 1-5**, the decompiler returns the smallest one that does, shows backups explicitly,
and reports its size.
**Goal amendment (2026-12-01, Nathan): combination size is a hyperparameter.** Item 2 of the consolidated goal becomes
"program-level intervention consistency up to `k_max` simultaneous interventions".
- Required: every single intervention ≥ tolerance; for 2 ≤ k ≤ k_max, mean agreement over k-sets ≥ tolerance, with the
  worst set and the share of passing sets reported.
- Reported, not required: the agreement-vs-k curve for all k, with random-subset Clopper-Pearson bounds.
- Default k_max = 2. k_max = ∞ forces near-whole-network programs on redundant models (19n, E016-A2).
- The decompiler returns the smallest program meeting the chosen k_max.
