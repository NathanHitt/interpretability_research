# Anticipated reviewer questions

Questions Nathan raised during the project (2026-11-29 onward). Each is a likely reviewer comment to address in
the write-up. Living document: add new questions as they come up, and update answers and evidence as experiments land.
"Evidence" points to `experiment_log.md` entries; "Status" says how well we can answer today.

---

## Q1. Can't two different algorithms give the same outputs (bubble sort vs quicksort)? How do you know which one you found?
**Short answer:** Yes, and it happens in our data. Case 24's documented algorithm matches on equal *positions*; the
decompiled program matches on equal *tokens*. Outputs are identical on every input. Behaviour alone cannot separate
them, so we use interventions inside the model.
**Evidence:** E001b (decompiled program), E003a (path test: token route necessary, position route irrelevant).
**Status:** answered for case 24; needs the same test on more cases (13, 103, 2).

## Q2. The decompiler paper already uses causal interventions. What is different here?
**Short answer:** Their intervention tests *sufficiency*: a small subgraph, with every removed edge replaced by a
learned constant (optimal ablation), reproduces the outputs at >=90% match. It does not test *necessity* (is each kept
part actually used?), cannot show redundancy (it keeps one of two backup routes arbitrarily), judges only on the
training distribution, and accepts primitives approximately. We add necessity and interchange tests on the original
model, exhaustively over the input space.
**Status:** conceptual answer complete; ICCD is the constructive version (not yet built).

## Q3. What causal analysis does the RASP decompilation use, precisely?
**Short answer:** Learned edge masks with optimal ablation (Li & Janson 2024); objective KL(original || pruned) +
lambda * expected number of kept edges; three granularities (components, full paths, query x key path products);
then primitive replacement accepted at ~0.9-0.96x match accuracy. Supports a sufficiency claim only.
**Status:** answered (see `code_maps/decomp-pruning.md`).

## Q4. How does the path test (H7) work?
**Short answer:** A head's attention score is a sum of token x token, token x position, position x token and
position x position terms. On the original model we remove one input route at a time from that head's query/key
(mean-ablate, shuffle), and read which removals break the output. Four outcomes: token-only, position-only,
redundant (either suffices), or jointly necessary.
**Evidence:** E003a, `scripts/h7_path_test.py`.
**Status:** implemented for layer-0 heads; needs extension to deeper heads.

## Q5. Why these specific InterpBench cases? Is the sample cherry-picked?
**Short answer:** Batch 1 is a purposive sample, chosen to cover each kind of RASP mechanism (token moving, counting,
neighbour comparison, MLP-only controls, one anomalous model) on small models that run on a laptop. Excluded:
numerical-output cases (decompiler cannot handle them), IOI models (too large), ~40 single-lookup MLP cases
(no attention structure to recover). It is not a random or complete sample.
**Status:** weakness. Batch 2 (remaining attention cases) is needed before making benchmark-wide claims.

## Q6. Does the method recover the exact algorithm, or just something similar?
**Short answer:** So far: the right components, and a behaviourally equivalent algorithm, which in the two cases we
tested turned out to be the model's actual mechanism rather than the documented one. Not yet shown in general.
**Evidence:** cases 24 and 13 (E002 interim, E003a). Cases 19 and 8 gave unreadable or bloated programs.
**Status:** partial; thin evidence (2 clean cases).

## Q7. Has this been done before?
**Short answer:** We found no published work applying this decompiler to InterpBench, certifying decompiled RASP
programs beyond sufficiency, or giving a faithful-by-construction decompiler for dense weights. Closest neighbours:
RaspFormer (GitHub, own decompiler on 6 InterpBench cases), Hadad et al. ICLR 2026 (certified *circuits*),
Lzicar NeurIPS 2026 (same function, different mechanism), Meloux et al. and Sutter et al. (limits).
**Status:** based on a targeted sweep, not an exhaustive search. Re-check before submission.

## Q8. Isn't it impossible to identify "the" algorithm (Sutter et al.; Meloux et al.)?
**Short answer:** Impossible without conditions. Sutter: with arbitrarily flexible read-outs, any algorithm can be
"found" in any network. Meloux: even with standard criteria, several explanations often fit. So our claim is
relative: under a fixed, simple way of reading the model (the exact D-RASP rewrite) and a fixed set of interventions,
on every input, the program matches the model's internal causal structure, and ties are reported, not hidden.
**Status:** framing settled; needs non-vacuity controls on random-init models (X7).

## Q9. The model does one concrete thing. Shouldn't interventions always reveal it?
**Short answer:** Usually yes. Ambiguity remains in three situations: (1) the model uses both routes as backups
(the honest answer is "both"); (2) the candidates differ only on inputs the model never sees; (3) a variable is
spread across neurons and many labellings fit. Case 24 resolved cleanly (situation none of these: single mechanism).
**Evidence:** E003a.
**Status:** answered conceptually; situations 1-2 need planted-mechanism tests (X4).

## Q9b. Example of "differ only on inputs the model never sees" (from E003b)
Cases 103 (swap) and 2 (reverse) are trained only on length-9 inputs, so the target-position lookup is a constant
permutation. "Compute length, then index" (Tracr) vs "hard-coded permutation" cannot be separated by any
intervention that resamples real inputs; only off-distribution probes (other lengths) could, and the model was
never trained there. Honest answer: not identifiable from this training distribution.

## Q10. Variables are in superposition and any carving of neurons is arbitrary. Is a carving-independent
"higher-level algorithm" even well defined?
**Short answer:** Yes, if carvings are restricted to a reasonable class. Then either all valid carvings give the
same algorithm (well defined), or they share a coarser common story (that part is well defined), or they disagree
(only input-output is). D-RASP already avoids neuron carvings: its variables are in token/position terms. ICCD's
canonical program merges internal states that no intervention can tell apart, so it needs no carving.
**Status:** conceptual; the canonical-program construction is a per-case checked property, not yet a proved theorem.

## Q11. What does a certified decompiler (ICCD) add over the existing one? Does it help build more interpretable networks?
**Short answer:** Trust (a stated, checked guarantee), visible redundancy, exact rather than ~90% rules, a
carving-independent description, and a way to audit benchmarks. It does not make networks more interpretable by
itself, but a certified program could be compiled back into a clean network proven equivalent to the original.
**Limits to state:** exhaustive proofs only at small scale; a faithful program can still be an unreadable table.
**Status:** claims from the design; untested.

## Q12. Is D-RASP expressive enough? Why not a richer language (RASP, C-RASP, ALTA)?
**Short answer:** As a base language it is exactly as expressive as the transformer (it is an exact rewrite), and that
exactness is what makes proofs possible. The limit is the library of readable primitives: no `k==q+1`, no counting
primitive, no symbolic form for MLPs, no numerical outputs.
**Planned:** an ablation adding counting (`selector_width`-style) and future-offset primitives. Likely future work.
**Status:** gaps observed (case 13 selectors, counting cases 7/14/44/63); ablation not run.

## Q13. The unpruned D-RASP program is already an exact description of the model. What exactly are you guaranteeing?
**Short answer:** The exact program is the model in other notation (up to millions of lines), so it explains nothing.
The guarantee is about the *shortening*: that the few-line program is a correct summary, meaning interventions on any
step of the short program and on the matching place in the model give the same result on every input, and nothing
the model relies on was dropped.
**Status:** conceptual answer complete.

## Q14. What if the model isn't running an algorithm at all, just a conditional probability sampler / lookup, so the program's intermediate variables mean nothing? (raised by Sarang, 2026-11-29)
**Short answer:** That is a possible outcome, and the method can detect it rather than assume it away. Interventions on
the model site where the program places a variable must change the output as the program predicts; for a structureless
input-to-output map they would not, and the only faithful description left would be a large table (no compression).
Any model computes its output distribution somehow; the empirical question is whether that computation compresses
into a few reusable steps.
**Evidence:** case 24 (removing token info into one head: 100% -> 3% sequences correct; removing position: no change);
case 13 (program's prev/next-token heads led to an exact rule at interior positions).
**Scope caveat:** InterpBench models are trained to have meaningful intermediates (friendly case). No evidence yet on
ordinary language models, where "partly algorithm, partly lookup" is plausible.
**Needed:** non-vacuity controls (X7): random-init models and deliberately wrong programs must FAIL the tests.
**Status:** conceptual answer; controls not yet run.

## Q15. Did the planted-redundancy test (E004) show the decompiler recovers the WRONG algorithm?
**Short answer:** No, more nuanced: it recovers an incomplete and structurally misleading one. Every mechanism it
reported is real and sufficient (the kept token head works alone), and outputs match 100%. What is wrong:
(1) omission of a planted alternative mechanism that also suffices alone; (2) inclusion of a head (L0H3) the model
does not need for its answers (it may still affect confidence, which the KL objective tracks); (3) two
interchangeable copies presented as jointly required. Accurate claim: under redundancy the program is a sufficient
sub-algorithm, not the model's full algorithm.
**Not shown:** a program asserting a mechanism the model doesn't use (e.g. "matches tokens" when interventions show
positions). Natural models tested so far (24, 13) show the opposite.
**Limits:** planted (artificial) redundancy; one base model; one seed; redundancy label depends on ablation type.
**Status:** answered for planted models; needs natural-model evidence and more seeds/cases.

## Q16. Is redundancy even part of an "algorithm"? What did E004 set out to show?
**Short answer:** Depends on the question the explanation answers. (1) Which function: no. (2) How the output is
produced on normal inputs: yes for parallel redundancy, since both routes are active and each supplies part of the
signal (dormant backups are a harder case). (3) What happens under change/damage (robustness, editing, safety): yes,
centrally. Our definition of "the model's algorithm" is causal abstraction, i.e. question (3).
**What E004 tested:** whether a sufficiency-based decompiler can detect redundancy, using models whose structure is
known by construction ("A or B").
**How results fit:** programs are perfect on (1) but make wrong interventional predictions on (3): pa's program
predicts removing the token head breaks the model (it doesn't; the position route takes over) and that L0H3 matters
(it doesn't); pc's program presents interchangeable copies as additive. Precise claim: behaviourally faithful, not
causally faithful, under redundancy.
**Limit:** planted redundancy; natural precedent exists (IOI backup name movers, Wang et al. 2022; Hydra effect,
McGrath et al. 2023) but our natural cases (24, 13) did not show it.
**Status:** answered for planted models.

## Q17. Case 103 / Result 3: what does "indistinguishable at fixed length" mean, and why does it matter?
**Short answer:** Documented program: (1) length via head L0H0 + MLP; (2) partner index via MLP (needs length for the
odd last position); (3) head L2H0 fetches the partner's token. Decompiled program: only (3), with a fixed swap pattern
(query 1→2, 2→1, …, 9→9). InterpBench trains only on length-9 inputs, so (1)-(2) output the same table on every input;
interventions that resample real inputs cannot move a constant (path tests: removing any input of L2H0's q/k changes
nothing). The two algorithms are behaviourally AND interventionally identical on the training domain.
**Significance:** (a) a concrete, data-induced identifiability limit (Meloux et al.), not a decompiler flaw;
(b) a benchmark-validity issue: InterpBench lists the length head/MLPs as ground-truth circuit, but its full-length-only
SIIT training never tested those alignments (interchange swaps 9 with 9), so circuit-discovery methods are penalised
for omitting components with no effect on any training input; (c) a certified decompiler must report
"constant on this domain / not identifiable" rather than silently choosing the short program.
**Link to Huang et al.:** they decompile length-generalising models (variable-length training), where positional
mechanisms must generalise; fixed-length InterpBench removes that pressure.
**Evidence:** E002 case 103 program (exp032; L2H0 argmax pattern [_,2,1,4,3,6,5,8,7,9]); E003b path tests (103 L2H0,
2 L3H0). Training-length fact VERIFIED: `circuits_benchmark/commands/train/iit/iit_train.py:309` calls
`case.get_clean_data(min_samples=20000, max_samples=120_000, seed=args.seed)`; `variable_length_seqs` defaults to False
(`tracr_benchmark_case.py:140`), which sets min_seq_len = max_seq_len (`:147-150`) → all training inputs full length.
**Status:** answered.

## Q18. If the decompiler simply prunes position heads ("doesn't like position heads"), isn't that equivalent to — or worse than — the redundancy failure?
**Short answer:** Different claim, both alarming. Redundancy failure (Result 2): the decompiler can see all mechanisms
but, under sparsity, keeps one of several sufficient routes — a structural limit of sufficiency-based methods; fix =
redundancy-aware criterion. Position bias: systematic under-weighting of position mechanisms — would mis-report even
single-route models (broader impact) but is a narrower, method-specific bias, fixable by rebalancing; says nothing
general about sufficiency. Existing evidence argues against a general position bias: natural cases 13 (pos x pos
selectors, confirmed by path tests) and 103 (fixed position pattern) keep position mechanisms.
**Test:** E004c single-route control (`ib24ps`: position head is the only route). Keeps it → omission in `pa` is
caused by redundancy. Drops it → investigate head-specific bias; weaken Result 2's causal attribution.
**Status:** control running.

## Q19. Is there a natural (non-planted) analogue of Result 2?
**Short answer:** Half of it. "Program includes components the model doesn't need": yes — case 19 (extra heads L1H1,
L1H2 unnecessary under zero and mean ablation); cases 14/7/8 extra heads unnecessary for their information (mean) but
supply needed constant offsets (zero). "Program hides a working alternative route": not in SIIT models — pairwise scan of
7 models finds no information-level (mean-ablation) redundancy; only constant-offset redundancy among inert heads under
zero ablation, which optimal ablation absorbs by design. SIIT trains non-circuit nodes inert, suppressing backups.
**Needed:** conventionally trained models with spare heads (cf. IOI backup name movers, Wang et al. 2022; Hydra effect,
McGrath et al. 2023): scan for redundant routes, then decompile.
**Evidence:** E005a/b (`runs/E005_*.json`).
**Status:** partial; natural "hidden route" analogue open.

## Q20. What exactly does the proposed decompiler aim to guarantee? Can it be stated formally?
**Short answer:** The program must include everything the model depends on and nothing else, and must predict the
model's response to interventions. Formally (notes/investigations.md, "Formal target"): G1 behaviour; G2 interventional
faithfulness P(x;σ_P) = M(x;τ(σ_P)); G3 completeness (edges outside the program have no effect, even jointly with
program interventions; catches hidden backups); G4 minimality (every variable has a causal effect; no smaller program
satisfies G1-G3; catches useless heads). Compact form: τ(V_P) = E*, the unique interchange-relevant edge set.
"No redundant parts" means no useless parts, not "one route only": real backup routes must be shown as OR.
**Relativity:** finite domain X, interchange interventions with real-input donors, D-RASP edge basis, argmax metric.
**Status:** definition settled; implementation (certifier / ICCD) not yet built.

## Q21. Do you guarantee 100% agreement? Won't exactness blow up program size or become intractable? Why not keep 90%?
**Short answer:** We keep an approximate tolerance (default 90%, as Huang et al.) for output and intervention agreement,
and report the actual worst-case/mean numbers; what changes is WHAT is measured. Hard requirements are structural and
cheap: completeness and minimality at the single-edge level (every edge whose single real-input swap can change an
answer is included; none whose swap never matters). Requiring exactness under all intervention combinations is avoided:
it is exponential and pulls in dormant pathways that only matter in combinations no real input produces (E006: head L0H3
irrelevant alone, relevant up to 23% only when a route head is also swapped; cf. Makelov et al.). Formal backing:
approximate causal abstraction with explicit error (Beckers, Eberhardt & Halpern 2019).
**Tractability:** single-edge relevance costs |E| x |X| x draws forward passes (minutes on 19,683 inputs for 4 heads).
**Status:** decided; implemented as a test script for layer-0 heads; full certifier not built.

## Q22. Is the "interpretable digital twin" motivation justified (nearly lossless, recompilable, predicts interventions)?
**Short answer:** Reasonable as motivation, not yet a result. Behaviour: largely shown (>= 98% sequence match for most
models; ~100% for 24, 103, 13; counting 90-99%; 63/44 no sparse program yet). Readability: partial (token-moving tasks
yes, counting no). Recompilation: untested as a standalone transformer (the simplified program already runs as a network
inside the decompiler's evaluation). Intervention prediction: the goal; current decompiler fails it under redundancy
(pa omits a head whose single swap changes 96% of answers); program-side predictions not yet computed quantitatively.
**Next:** (1) compute program-vs-model intervention predictions quantitatively; (2) compile a program to standalone
weights and test.
**Status:** framing settled; two capabilities untested.

## Q23. Does the certified decompiler work on the models the original paper used, not just InterpBench?
**Plan (X10):** evaluate on all 48 released models of Huang et al. (algorithmic tasks + formal languages). These are
conventionally trained (natural redundancy possible: natural test of Result 2), use LayerNorm (linear-LN approximation
error must be reported), are trained on variable lengths (Result-3 ambiguities become testable), and are too large to
enumerate (how to extend guarantees there is deferred until the method exists). No ground truth: compare against the
paper's reported programs.
**Status:** planned after the certified decompiler is built.

## Q24. Why does LayerNorm add error to the decompilation?
**Short answer:** The exact RASP rewrite needs the residual stream to be a sum of separable contributions (embeddings,
head outputs, MLP outputs). LayerNorm divides by the standard deviation of the whole vector, so each contribution's
downstream effect depends on all the others; paths stop being independent units. Huang et al.'s linear-LayerNorm
assumption replaces the input-dependent variance with a per-layer constant, which restores linearity but is exact only
if the variance is the same on every input; otherwise the rewritten program already differs from the model before any
pruning. Our InterpBench models have no LayerNorm, so the rewrite is exact.
**Status:** answered; magnitude on Huang et al.'s models to be measured in X10.

## Q25. Are the original decompiler's reported accuracies reliable?
**Short answer:** Mostly, with one edge case found: when a pruned graph is empty, stages 2-3 skip both training and
testing and copy the previous stage's metrics, so a reported stage-3 accuracy can be stale (bce_tomita1: reported 1.0;
the actual stage-3 model outputs zero logits, 0% agreement, because stage-2/3 LayerNorm drops its bias and relies on an
untrained output constant). Exhaustive checking caught it; the stage-1 program is exactly faithful (6,275/6,275).
**Implication:** independent re-evaluation of reported programs (our enumeration check) is worth doing as standard.
**Status:** documented (E007).

## Q26. Isn't "an edge is relevant if swapping it can change any answer" too strict on real models?
**Short answer:** Yes. S1/S2 on InterpBench case 2: 14 of 16 heads flip some answer under single swaps, 13 of them on
only 0.02-0.4% of inputs. We define relevance with a minimum effect size δ (default 1%, consistent with the 90%
agreement tolerance), report every edge's effect size so δ is visible, and require the JOINT effect of all excluded
edges to stay within the global tolerance (small per-edge effects can add up).
**Status:** definition updated (notes/investigations.md, "Relevance tolerance"); δ to be calibrated across models.

## Q27. If interventional faithfulness requires nearly the whole network, what is gained over just reading the network?
**Short answer:** That is the case only where the model's behaviour under perturbation is distributed (E011: planted
models, histogram, dedupe, swap); for non-redundant models 1-2 heads are exactly consistent. Reporting a size-vs-
intervention-consistency curve makes this explicit: it says how much of the network a faithful account needs, and the
original decompiler's single compact program can badly mispredict interventions on redundant models (pa 13%).
Also open: path-level D-RASP programs may achieve the same consistency with less (level B).
**Status:** partial; level B and GPT-2 pending.

## Q28. If the program gives the same answers, how can it depend on something the network does not?
**Asked as:** "tell me more about this spurious dependence?" (Nathan, 2026-11-30, after E012).
**Short answer:** Same answers on clean inputs constrain only the sum of the program's routes, not which route carries the
information. Two mechanisms observed (E012): (1) the program approximates a head that the network parks on BOS, and the
approximation leaks ~10% of attention onto tokens, importing a signal the network's head never carries (count of 'a';
removing the head makes the program *more* accurate, 99.2→99.99%); (2) the network has a backup (L1H1 vs L1H0+L1H2 in
dedupe), the program keeps only one copy, so in the program that copy is load-bearing while in the network swapping it does
nothing. Only interventions expose either; and the repair differs (remove vs add backups), so it has to be decided by
testing the program itself. Result 5 in the summary PDF.

## Q29. Is the readable program (after naming primitives) faithful, or only the numeric pruned graph?
**Asked as:** "what does level b v2 answer?" (Nathan, 2026-11-30).
**Short answer:** E013. At the level of whole heads the readable programs behave like the pruned ones (naming changes
little). At the level of individual lines they often do not: 17 of 38 program variables respond to swaps like the
network part they name. The main reason is that the network keeps the same information on several paths (the raw token
embedding and MLP re-encodings of it), and the program's line names one path that the network may not use (swap-
neighbours: program reads the token directly, the network's head ignores that path and reads MLP0's copy). Whether this
counts as unfaithful depends on the alignment: per-path alignment (what the code literally says) fails; an alignment that
maps a variable to all copies of the information could pass — to be tested.

## Q30. Why not count every path whose swap changes the answer, including paths into heads that do nothing?
**Context:** E014 — case 24: swapping MLP0's part of L1H2's key input changes 77% of answers, although swapping L1H2's
whole output with its value on another real input changes 0.2%.
**Short answer:** a swap of one input path of a head mixes two inputs inside that head and can produce a head output no
real input produces (the head normally attends to a fixed place; the mixed key moves its attention). Requiring programs
to predict this would force them to model the off-manifold behaviour of heads that never matter on real inputs. We
therefore anchor path relevance on nodes that matter under whole-output swaps (D14) and report the other edges as a
diagnostic. This is a choice of intervention class, stated as such; the unanchored set is available.

## Q31. Does handling LayerNorm faithfully destroy line-by-line readability?
**Asked as:** "it's pretty important that the code remains readable line by line without being position dependent.
that's what makes it code" (Nathan, 2026-11-30).
**Short answer:** Explicit normalisation lines (`s = norm(a, b, c)`) are faithful and self-contained, but they make every
downstream line's contribution depend on context, so lines stop being readable in isolation. Requirement adopted (D15):
each line is a fixed function of its declared inputs. A non-linearisable LayerNorm is absorbed into the tables of the
lines that read it, which declare the variables the scale depends on. This is always possible in D-RASP because variables
are categorical. The price is table size rather than context dependence; whether the tables stay small is empirical
(E015e). Alternative: decompile an LN-free fine-tuned copy and measure the extra gap.

## Q32. Why does it matter that the program responds to interventions like the network, if it already gives the same answers?
**Asked as:** "why is it useful to have a model which responds the same way to interventions?" (Nathan, 2026-11-30).
**Short answer:**
1. **Identical outputs do not identify the mechanism.** A lookup table, or any of many algorithms, matches outputs;
   interventions separate them. Planted pa matches 100% of outputs while omitting a used route.
2. **Uses of explanations are interventional.** Editing, steering, debugging and safety fixes act on internal parts.
   A program that hides a backup (Hydra effect; dedupe, swap neighbours) or names the wrong carrier (Result 6) leads to
   edits that fail or target the wrong part.
3. **Swaps probe internal states no single input produces.** Agreement there is evidence that the program captures the
   mechanism, not a memorised table, which supports predictions off the training distribution (cf. P3: the composed
   induction primitive held across periods, a fixed offset did not).
4. **It makes the program a trustworthy stand-in** (the interpretable-twin motivation): experiments on the readable
   program transfer to the network.

**Limits.** The guarantee is relative to the intervention class (single swaps of real values, within tolerance) and to
the chosen decomposition (Result 3).

## Q33. How is this different from circuit analysis?
**Asked as:** "how does this differ from circuit analysis" (Nathan, 2026-11-30).
**Short answer.** Circuit analysis (IOI, ACDC, path patching) identifies which components matter. It validates mainly by
average behaviour recovered with the complement ablated. Component meanings are human interpretations, tested
separately. Our output is an executable, self-contained program whose lines state what each part computes, and each
line is checked by interchange interventions (G2), with completeness and backups shown as alternatives (G3), nothing
spurious (G4), and worst cases reported. Path relevance (E014) is the circuit-discovery step inside the pipeline.

Concrete differences:
- A circuit can be right about membership but wrong about function (Result 6: the fetch head is in the circuit, but
  "reads the token" is false).
- Averages hide failing intervention classes (Result 5).
- Ablation choice flips conclusions (E004 mean vs zero), which real-value swaps avoid.

Closest prior work: causal abstraction / interchange interventions (Geiger et al.). We apply it to automatically
decompiled programs rather than hand-written hypotheses. The Huang et al. decompiler provides circuit + naming but
verifies only outputs.

## Q34. Which interventions are NOT covered, and how might the guarantee fail to be robust?
**Asked as:** "what are interventions we don't test? in what way may it not be robust?" (Nathan, 2026-11-30).
**Not covered.**
1. Multi-swaps: only single swaps are required; combinations are sampled and reported. Joint effects and backups are
   exactly where programs may fail (E006: L0H3 matters only jointly).
2. Values no real input produces: zero / mean ablation (partly checked, E010), steering / activation addition, scaling,
   adversarial activations. Categorical D-RASP variables often cannot represent them.
3. Finer granularity than lines: neurons, directions, SAE features, and the unexplained remainder of a named primitive
   (e.g. ~45% of L9H1).
4. Position-specific patches: we swap a component's output at all positions at once.
5. Inputs outside the finite domain: other lengths (Result 3), tokens, contexts. Donors come from the domain.
6. Weight interventions: fine-tuning, pruning, ROME-style edits.
7. Agreement measure:
   - final argmax only, so right answers for wrong internal reasons are possible and probabilities are not compared;
   - 90% tolerance with averages, so failures can cluster on important input classes (aaaastar decision positions);
   - random rather than adversarial donors.

**Cheap additions:** position-specific swaps; sampled swap pairs with per-pair agreement; intermediate-variable
agreement (program variable vs the network part it names) under swaps; per-class worst cases.
**Inherent limits** (state as scope): off-distribution values and sub-line granularity.
**Refinement (2026-11-30).** New values split into two cases.
(i) Any legal value of a line's type (even unrealisable in context) is testable exactly, because path maps are linear
    in one-hot values: E016-E value interventions, stronger than swaps.
(ii) Activations the program cannot express (steering, random, scaled) are out of scope by decision; stated as the
     limit of the guarantee.

## Q35. When fitting the program's parameters under interventions, do we need a held-out test set? The goal is not to generalise, but to fit this specific model.
(Asked 2026-12-01, during V1-IIT.)
Mostly no.
- The program is fitted to one network against a fixed list of tests: single swaps, deletions, combinations up to
  k_max. If the certificate claims exactly that list, fitting on it and checking it is like a compiler meeting its
  spec, not learning a function that must generalise.

Two places where held-out data still matters:
1. **Statistical bounds.** Clopper-Pearson bounds are valid only on samples independent of the fit. Fit on some
   inputs and donors, certify on fresh ones. Cheap.
2. **Interventions that cannot be listed in advance.** "Editable like code" includes functions a user writes later.
   A family kept out of the fit (e.g. function swaps or k = 2 combinations) is the only evidence the program captures
   the mechanism rather than the test list. It is a sanity check, not part of the certificate.

Overfitting risk grows with free parameters: negligible for per-line scales; real for a refitted MLP table.

## Q36. Is the decompiler-based approach at its end? From first principles: given the network, how should we align a RASP program that models how it actually computes, and stays programmable?
(Asked 2026-12-01, after V1b: programs 2-12x the original decompiler's size, model 2 ~100x.)

**Why the decompiler approach grows.** Its variables are residual-stream PATHS (embedding -> heads -> consumer).
- Tests are defined in that basis: delete, swap or set each path.
- Faithfulness therefore requires every path the network uses, including backup routes (redundant copies) and
  long chains.
- Size scales with the number of paths, not with the algorithm. Training cannot remove a path that a test needs.
  The remaining levers (stand-ins, scales, tables) were tried on case 24.

**First principles = causal abstraction** (Geiger et al.). A program P plus an alignment tau from program variables to
network sites (subspaces or partitions of the residual at a layer and position) such that, for program-level
interventions I, N(tau(I)) ~ P(I). Tests are defined on the PROGRAM's variables. tau decides what each one means in
the network. Backup heads that carry the same variable fall inside one aligned site: one line, not ten paths.

**Variable-first construction** (proposal):
1. **States.** At each layer boundary and position, group residuals by downstream behaviour: two residuals are equal
   if they give the same outputs when patched into any context (Myhill-Nerode style). Tiny RASP models should have
   few classes (MLP0 in case 24 read 12 distinct values).
2. **Variables.** Factor the states into a few named variables (token, position, aggregates), each aligned with a
   small subspace (distributed alignment search) or a partition.
3. **Lines.** Each new variable = select/aggregate of earlier variables, with the predicate a table over
   (query var, key var) and possibly several heads jointly; or a map (MLP) as a table.
4. **Honesty checks** (against alignment illusions, Makelov et al. 2023):
   - the complement of the aligned sites must be inert (constant replacement changes nothing); this is our pre-check;
   - interchange on held-out base/donor pairs;
   - low-dimensional or discrete alignments only.
5. **Certification** unchanged: program-level swaps, deletions, value settings and edits, per-size CP bounds.

**Cheaper middle way inside the current framework.** Group paths that carry the same information into one line;
test the group jointly. This removes the backup blow-up but keeps the path basis.

## Q37. Since the decompiled programs are too big, could we preprocess the network (prune / simplify it, as in Sparse Feature Circuits or Causal Mechanism Reduction) before handing it to the decompiler?
(Asked 2026-12-05, after reading Marks et al. 2024 and Asiaee 2026.)

**Guarantees compose.** Write N' for the preprocessed network and P for the program.
- If P matches N' under each test with disagreement d2, and N' matches N under the same test with disagreement d1,
  then P matches N with disagreement <= d1 + d2 (union bound).
- So preprocessing is allowed only if N' is itself certified against N on the same intervention family. Clean
  accuracy is not enough.

**Deleting backups cannot help under per-head tests.** The size comes from backup routes that matter only under
interventions: delete the main head and the network falls back on the backup. A pruned N' without the backup fails
exactly those tests on N. Whatever preprocessing removes, the test list must also stop asking about it.

**What preprocessing can legitimately do:**
1. **Intervention-aware constant folding** (CMR adapted).
   - Fold units/paths into biases if they are constant under the WHOLE test family, not just on clean data.
   - Check jointly, not per unit. CMR's large off-diagonal curvature is our 19n compounding.
   - Exact where it applies; gains are probably modest.
2. **Merge redundant components into virtual components.**
   - A backup group computing one variable becomes one component (sum of the members); one program line.
   - Exact on clean inputs and on group-level interventions.
   - Per-member tests ("delete only the backup") are then below the program's granularity. This is a decision about
     the test list, not a technical step.
3. **Basis change** (the SAE lesson): re-express the residual / head circuits in a feature basis (token, position,
   aggregate values) so each component reads few features. Exact (a rotation); shrinks q/k pair lists and
   primitives, not the number of components.
4. **Certified distillation** (interchange intervention training): train a smaller N' on clean + mapped interventions,
   certify d1, decompile N'. Consistent with Q35 (the certificate claims the test list only). Risk: N' may pass with
   a different mechanism; held-out families are the check.
5. **Not allowed:** fine-tuning N itself to drop redundancy. It changes the object being explained.

**Key decision:** the test granularity. At per-head/per-path granularity, the size is mostly irreducible. At
per-variable granularity (merged groups), options 2 and 4 become available and the program can be small.

## Q38. Can abstraction (like loops and functions in code) make the program more compact, losslessly?

Yes, but each kind of abstraction has a different gain, and a different catch for an editable twin. Two meanings of lossless:
- **(a) Exact refactoring:** the same function, and the same response to every intervention we map.
- **(b) Lossless only with respect to the test list.**

Only (a) is free. Anything that merges things that are only approximately equal needs certification.
The finite input domains help here: equalities can be checked exhaustively.

**Abstractions available:**
1. **Variables instead of paths (common-subexpression elimination).**
   - Path enumeration is the program "inlined": a head output read by several readers is copied into every path through it. RASP's native form names it once (`a = aggregate(select(q, k), v)`) and reuses it.
   - Exact, because attention is linear in its values for a fixed pattern and readers sum their inputs. The path form is the expanded polynomial; the variable form is the factored one.
   - Path count can grow exponentially with depth; the variable form grows linearly.
   - Measured (reader paths -> components / read-edges): 14 folded 9 -> 4 / 12; 19n folded 33 -> 8 / 39; 103 folded 26 -> 6 / 29; 2 pre-repair 646 -> 19 / 181.
   - Shallow models gain nothing. Model 2 shrinks 3.6x.
   - Catch: a test that deletes one route through two heads becomes "difference of two edges" rather than one edit.
2. **Functions (templates).**
   - Heads or MLP tables that are the same function up to parameters become one named primitive, instantiated with arguments. Examples: attend-to-previous, attend-to-BOS, count, histogram.
   - Lossless when the instances are exactly equal on the domain; checked by enumeration.
   - Catch: editing the function edits every instance. In the network they are separate weights, so the editable unit changes, as in Q37 option 2.
3. **Closed forms for tables.**
   - An MLP or select table over a finite domain may be a simple function (threshold, x+1 mod k, equality). Swapping a table for its formula is exact if it matches every entry.
   - The biggest readability gain per unit of effort. Primitive matching already does part of this.
4. **Symmetry / quotienting.**
   - Tokens or positions the network treats identically in every reachable state become one category. E.g. on 14, b and c gave identical answers under every L0H0 value setting so far.
   - Exact only if verified over all states and interventions.
5. **Loops.**
   - RASP already loops over positions implicitly: select / aggregate is per-position SIMD.
   - Loops over layers only exist if layers repeat the same computation. Rare in 1-4 layer models.
6. **Constant folding (M2) and dedupe (M1)**: already tried. Only exact copies are lossless.

**The rule for a twin:** an abstraction must commute with the edits we want to make. Mapping an abstract edit (change the function, merge the category) back to the network must give the network the behaviour the edited abstract program predicts. Factoring into variables (1) and closed forms (3) satisfy this automatically. Templates (2) and quotients (4) only satisfy it for edits that respect the sharing.

**Q (2026-12-06). Is per-position mean deletion a meaningful test for position-coded components?** On 103, MLP0 and MLP1 output position codes on clean inputs, so "delete = per-position clean mean" leaves them unchanged, and the hard partner(i) rewrite passes these tests trivially. With global-mean deletion (M5), partner fails, because the network's L2 heads lose the partner when the position code is removed. Options:
- (a) Add global-mean deletion as a second delete test.
- (b) Keep per-position means and say explicitly that the delete tests cannot see position-only information.
- (c) Choose the deletion baseline per component from what it encodes.

**Q (2026-12-06). Is the twin a causal abstraction (Geiger et al.) of the network?**
- **The candidate high-level model is the self-contained program (M8), not the M7 twin.** The M7 twin contains the network.
- **Our tests are interventions on aligned low-level variables, compared at the output:**
  - swaps = interchange interventions;
  - value settings = hard interventions, including unrealisable values;
  - deletions = constant interventions;
  - q/k tests = interventions on edges.
- **This is approximate causal abstraction (IIA-style)**, tested on sampled interventions with a per-position threshold, by size.
- **Missing for a formal claim:**
  - (1) An explicit alignment map τ (program variable → network components / paths / subspaces).
  - (2) A translation ω of each low-level intervention into a high-level one. For mean deletion this is ambiguous (M9 smoke test: marginalise vs plug in the mean value).
  - (3) Agreement on intermediate variables, not only outputs (cf. E016-C).
  - (4) Low-level interventions on components outside the alignment must be stated as a stronger requirement ("these do not matter"), not as part of the abstraction definition.
