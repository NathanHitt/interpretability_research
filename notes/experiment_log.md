# Experiment log

Append-only, newest last. Each entry: ID, date, goal, setup, result, conclusion, next steps.

---

## E000 — Setup (2026-11-28)
- Found papers (see `references.md`). Cloned code into `external/`.
- Env: macOS, 8 CPU, 16 GB RAM, Python 3.12, torch 2.6.0, no GPU (MPS available maybe).
- Project venv: `.venv` (uv). NOTE `python` is aliased to system python in this shell — always call `.venv/bin/python`.
  Pins that matter: transformers 4.49, transformer-lens 2.15.4, datasets 2.21 (pyarrow compat), numpy 1.26, tracr (FlyingPumba fork), jax 0.7.1.
- Code maps of both repos (from 4 parallel reader agents) saved in `notes/code_maps/`.

---

## E001 — Exact conversion of InterpBench SIIT models into decompiler-compatible GPT-2 (2026-11-29)
**Goal:** the decompiler only consumes HF `GPT2LMHeadModel` (with LN, tied unembedding, causal mask,
next-token labels). InterpBench models are TransformerLens, no LN, separate output vocab, per-position labels,
21/84 bidirectional. Build an *exact* bridge without editing the decompiler repo.

**Setup:** `src/ibdecomp/{cases,convert,adapter}.py`, `scripts/verify_conversion.py`.
- Residual embedded as `[x, -(Σx)-c, c, 0…]` (always zero-mean, c=1 from wpe) → linearised LN is exactly identity
  (LN modules swapped for IdLN with eps=0; lr_LN_var=0).
- b_Q, b_V, b_U and output-vocab masking folded into the constant direction (= part of the `wpe`/pos path);
  b_K dropped (softmax-invariant). Heads zero-padded; W_Q rescaled for 1/sqrt(dh').
- Shared vocab: input value v and output value v share id str(v) → `inp==out` primitive applicable.
- Next-token shift: input `[BOS] x1..xn [EOS-dummy]`, labels `[pad,pad,y1..yn]`; dummy at extra position n_ctx,
  masked as a key for bidirectional models (attn.bias buffer overridden at load time).
- **Temperature:** SIIT logits are huge (max |logit| up to 1.3e6 for case 44, median top-1 margin 15k) which made
  the pruning KL explode (KL≈18, never converges, 5000-step cap). Logits divided by T so median top-1 margin = 10.
  Argmax-preserving ⇒ same algorithm, match accuracy unchanged. T per case recorded in `ib_meta.json`.
- Labels: RASP ground truth via the case's program evaluator; positions where RASP gives `None` are masked.

**Result:** (`runs/E001_conversion.json`) all 41 downloaded categorical cases convert with relative logit error
≤5e-5 and 100% argmax agreement with the TL model. SIIT models are 100% accurate vs RASP labels on all except:
- **Case 13 (token trend)**: SIIT model only 11% position accuracy vs its documented RASP program
  (`SequenceMap(compare, tokens, shift_by(-1, tokens))` = compare with NEXT token). The compiled tracr model
  *does* match RASP (checked by compiling), so the SIIT model implements something else — apparently comparison
  with the PREVIOUS token. → InterpBench's published case-13 model disagrees with its stated ground truth.
  Good test case: can decompilation reveal the actual mechanism? (see I2)
- Numerical cases 3, 4, 39 excluded (decompiler requires categorical outputs).

**Conclusion:** conversion is exact; the 41 categorical cases are usable. H5 (architecture mismatch) mostly
refuted — every blocker had an exact workaround.

---

## E001b — Pipeline smoke test on case 24 (2026-11-29)
**Setup:** `src/ibdecomp/delineate_local.py` (local port of delineate: same coefficient bookkeeping, thread pool
of subprocesses instead of HTCondor), `scripts/postprocess.py` (MLP primitives → attention/unembedding
primitives → D-RASP code; heatmap plotting disabled), `scripts/collect.py` (report + ground-truth comparison).
Tiny budget (granularity 4, 4 stage-1 runs, 1 parent × 1 try for stages 2/3).

**Issues found & fixed:**
- delineate's early stop ("KL > unigram-baseline KL for 3 logs") kills every run on near-trivial tasks: case 24's
  unigram baseline already has match acc 1.0 and KL 9e-4, while normal pruning shows a transient KL spike (~0.7)
  before recovering. Floor the threshold at 1.0 nat (`BASELINE_KL_FLOOR`).
- frontier filter `acc > baseline_acc` drops everything when baseline acc = 1 → relaxed to `acc >= min(baseline, 0.9)`.

**Result:** case 24 ("first occurrence", ground truth `Aggregate(Select(indices, indices, EQ), tokens)`):
137 → 12 edges (stage 1) → 4 (stage 2) → 1 (stage 3), match acc 1.0. Final D-RASP (all primitives, ~30 s post-proc):
```
1. s1 = select(q=token, k=token, op=(k==q), special_op=(uniform selection))   # layer 0 head 0
2. a1 = aggregate(s=s1, v=token)                                              # layer 0 head 0
3. logits1 = project(inp=a1, op=(inp==out), special_op=(uniform selection))
4. prediction = softmax(logits1)
```
Kept head = exactly the ground-truth head L0H0; 3 non-circuit heads + both MLPs pruned (H3 ✓ here). But the selector
is token-equality, not index-equality: functionally equivalent for this task (both return the current token), so the
decompiler expresses the head via whichever input (token vs pos) suffices — first datapoint for H1 being only
"behaviourally" true. Cost: whole pipeline ~7 min wall-clock for this model.

---

## E002 — Main sweep, batch 1 (started 2026-11-29 10:35)
**Cases:** 24, 14, 7, 63, 44, 13, 19, 2, 103 (attention-bearing) + 8, 53 (MLP-only controls).
**Budget per model:** granularity 8, ≤16 stage-1 runs, ≤6 frontier parents × ≤2 tries for stage 2 and 3;
split_mlps=True; 7 parallel single-thread workers. Chosen program = sparsest stage-3 run with match acc ≥ 0.9
(paper's rule). Outputs: `runs/E002/`.
- **11:50 restart with split_mlps=False.** With split_mlps=True, stage 2 replaces each MLP by fresh randomly
  initialised per-path MLPs (500-step pretraining). On SIIT models these fail to imitate the original MLPs
  (case 8: KL 3.7→6 after pretraining, early stop, acc_match 0.0 at stage 2, 35 min wasted). Following the
  decompiler README's fallback, E002 now uses split_mlps=False (original MLP kept; MLP primitives are the
  multi-source set erase / keep_one / combine). 68 finished stage-1 runs reused (stage 1 is independent of
  split_mlps); split=True stage-2 attempts left on disk but ignored.
  Throughput note: ~1 run/min aggregate on 7 workers (stage-1 runs 3–10 min each under contention).
- **14:35 bug fix + restart.** My relaxed frontier filter `acc >= min(baseline_acc, 0.9)` admitted failed runs
  (acc 0, 0 edges — always first on the Pareto frontier) as stage-2 parents whenever baseline acc ≈ 0, wasting
  parent slots (case 53 got no stage-3 success: its only good parent, 3 edges @1.0, fell to 0.68 in 2 tries).
  Fixed to `acc > baseline_acc or acc >= 0.9`. Restarted 14, 7, 63, 44, 2, 103, 53 (stage-1 reused) and added
  variants 19n, 13n (RASP-None positions scored). Finished with old filter (results kept): 24, 19, 8, 13.
- Early look, case 19 (masked-None variant, exp013, 7 edges): NOT readable — L0H0 selectors are dense rounded
  matrices (e.g. pos×pos 205/256 nonzero) rather than `k==q-1`; L0 MLP unconverted (`mlp(token+pos+a1+a2)`).
  With None positions masked the task is ~identity on scored positions, so this variant is weak evidence anyway.

### E002 interim result — case 13 decompilation explains the anomaly (2026-11-29 ~15:40)
Chosen program (exp022, 2 QK edges, match 0.998 → 1.0 after primitives):
```
s1 = select(q=pos, k=pos, op=ⓐ)   # L0H0   rounded matrix; argmax_k per query q = q-1  → PREVIOUS token
a1 = aggregate(s1, v=token)
s2 = select(q=pos, k=pos, op=ⓑ)   # L0H1   rounded matrix; argmax_k per query q = q+1  → NEXT token
a2 = aggregate(s2, v=token)
m1 = mlp(token + a1 + a2)          # L0 MLP (unconverted)
m2 = mlp(m1)                       # L1 MLP
prediction = project(m2, inp==out)
```
Kept nodes = exactly InterpBench's ground-truth nodes (L0H0, L0H1, MLP0, MLP1); all other heads pruned.
Guided by the program, tabulating the model's output vs (prev, cur, next) over all 3^9 inputs: output is a
**deterministic** function (purity 1.00 on all 27 triples at interior positions):
  `out = 'increasing' if cur>next; 'decreasing' if cur<next; if cur==next: sign(cur-prev) ('constant' iff prev==cur==next)`
i.e. the documented `cmp(cur, next)` with increasing/decreasing **swapped**, tie-broken by the PREVIOUS token.
This predicts the earlier best single-comparison fit exactly (2/3 + 1/9 = 0.778 ≈ 78%).
Takeaways:
- The decompiler recovered the *actual* mechanism of a model that deviates from its documented algorithm —
  strongest evidence so far that it can reveal internal algorithms, not just re-describe the intended one (I2 resolved
  at the selector level; the MLP's function is the 27-row table above, not converted to a primitive).
- Primitive-library gap: both selectors are clean offsets but were not matched to primitives (library has k==q-1 but
  no k==q+1 — it was built for causal models); they appear as rounded matrices with off-diagonal noise.
- Other finished models: case 24 → 4-line fully-primitive program (correct head, token-eq instead of index-eq);
  case 19 (masked variant) → extra L1 heads, unreadable; case 8 (identity control) → 15 lines, 5 spurious heads
  (likely search-budget artifact: baseline acc 1.0 collapses all accuracy bins so stage 1 stops after 4 coefs ≤1e-3).

---

## E003a — H7 path test, case 24 head L0H0 (2026-11-29)
**Setup:** `scripts/h7_path_test.py 24 0 0` on the ORIGINAL TL model, exhaustive over all 3^9 = 19,683 inputs.
Interventions only on L0H0's query/key inputs (value path and rest of model untouched): mean-ablate token part,
mean-ablate position part, both, shuffle positions; q-only / k-only variants. Plus attention anatomy and
score-term decomposition. Output: `runs/E003/h7_case24_L0H0.json`.

| intervention (q,k of L0H0) | pos-acc | seq-acc | attention TV shift |
|---|---|---|---|
| none | 1.000 | 1.000 | 0 |
| token ablated | 0.741 | 0.030 | 0.49 |
| position ablated | 1.000 | 1.000 | 0.42 |
| positions shuffled | 1.000 | 1.000 | 0.42 |
| both ablated | 0.574 | 0.001 | 0.78 |
| token ablated q-only / k-only | 0.494 / 0.495 | ~0.002 | 0.59 / 0.53 |
| position ablated q-only / k-only | 1.000 / 1.000 | 1.000 | 0.004 / 0.42 |

Attention anatomy: 64% mass on self, 36% on same-token-elsewhere, 0% BOS, 0% other.
Score-term magnitude (mean |variation|): tok·tok 348, tok·pos 47, pos·tok 35, pos·pos 7.6.

**Conclusion:** the model implements **token-matching** (decompiler's `select(token, token, k==q)`), NOT Tracr's
`Select(indices, indices, EQ)`: token route necessary (both q and k sides), position route neither necessary nor
sufficient (shuffling positions changes no output). Position contributes only a behaviourally-irrelevant
self-preference (64% self vs uniform over same-token keys), which the decompiler pruned → L4/behaviour faithful,
but an L5 (attention-pattern) gap. Not redundancy — a clean single mechanism.
⇒ H7 **supported** for case 24 in the strong sense: the decompiled program differs from the documented algorithm and
the decompiled one is the mechanism the model uses. Second case (after 13) where the decompiler is more accurate
than InterpBench's ground-truth labels below the node level (SIIT constrains node outputs only).
- **16:00 case 53 (MLP-only control) → no stage-3 success, even after the frontier fix.** Stage 1: 3 edges @ 1.000.
  Stage 2 from that parent: acc 0.683 at coef 2.5e-2 AND at 5e-3 (identical) → not over-pruning; something is lost in
  the stage-1→2 handover (candidates: 500-step OA pretraining insufficient, V-bias zeroing / path unrolling with
  non-split MLP, MLP→MLP path). TODO diagnose when CPU is free (run stage 2 with coef 0 from exp012 and inspect).
  Also: parent filter `acc > baseline_acc` admits acc-0.002 runs when baseline is 0 → tighten to
  `acc >= max(0.5, baseline + 0.5*(1-baseline))` or similar.
- **~16:55 sweep died with the Claude session** (driver was a child of the session). Finished by then: 24, 19, 8,
  13, 2, 13n, 19n (53 → no stage-3 success). **17:57 relaunched** 14, 7, 63, 44, 103 fully detached (parent = launchd),
  with resume extended to reuse completed stage-2/3 runs (matching split_mlps, parent re-selected; ≤ tries per parent).
  Side effect: case 63's stage-3 run exp040 (0.983 @ 20 edges) is not reused because its parent exp039 is no longer
  selected (parent exp016 already had 2 stage-2 tries).

---

## E004 — Planted redundancy test (X4), case 24 (2026-11-29 ~18:30)  [HIGH PRIORITY]
**Question:** when a model has two routes that each suffice, does the decompiler report both, or silently keep one?
**Construction** (`scripts/plant.py`, weights in `external/hf/planted/`): overwrite inert head L0H1 of case 24.
- `pc` (planted copy): L0H1 := exact copy of the circuit head L0H0 (token-matching); both W_O × 0.5.
- `pa` (planted alternative): L0H1 := position-only "attend to self" head (Tracr's documented mechanism; key direction
  orthogonal to all token embeddings, score increasing in key position + causal mask); V/O copied from L0H0; both W_O × 0.5.
**Verification on all 3^9 inputs:** both planted models agree with the original model's argmax on 100% of positions;
planted pa head puts 1.000 mean attention on self.
| seq-acc | pc50 | pa50 |
|---|---|---|
| intact | 1.000 | 1.000 |
| ZERO-ablate L0H0 | 1.000 | 1.000 |
| ZERO-ablate L0H1 (planted) | 1.000 | 1.000 |
| ZERO-ablate both | 0.0001 | 0.0001 |
| MEAN-ablate L0H0 | 0.664 | 0.644 |
| MEAN-ablate L0H1 | 0.664 | 0.651 |
| MEAN-ablate both | 0.0001 | 0.0001 |
⇒ Ground truth under removal (zero ablation): clean OR-redundancy (either head suffices). Same at W_O scale 0.75/1.0.
Side finding: under MEAN ablation the same models look jointly necessary (AND): mean ablation injects the average
head output, which interferes. The redundancy label itself depends on ablation semantics (cf. Miller et al. 2024).
**Decompiler run:** converted as `ib24pc`, `ib24pa` (seq-acc 1.0 after conversion); `scripts/delineate.py E004 24pc 24pa`
(split_mlps=False, default budgets). Prediction (H7 failure mode): kept heads = exactly one of {L0H0, L0H1}.
**Results (19:03):** `runs/E004/`, heads kept per run via `groundtruth.pruned_nodes`.
- **pa (token-match head L0H0 OR planted position-match head L0H1):** final program (exp006, 2 QK edges, match 1.0):
  ```
  s1 = select(q=token, k=token)   # L0H0      a1 = aggregate(s1, v=token)
  s2 = select(q=token, k=pos)     # L0H3      a2 = aggregate(s2, v=token); a3 = aggregate(s2, v=pos)
  m1 = mlp(a2 + a3)               # L0 MLP
  prediction = softmax(proj(a1) + proj(m1) + bias)
  ```
  The planted position mechanism L0H1 is absent from the final program and from EVERY sparse run (5/5 runs with
  <=14 edges keep {L0H0, L0H3}). Instead it recruits L0H3, an originally inert head. Zero-ablation on the real
  planted model: L0H3 is unnecessary (removing it alone, with L0H1, or with L0H0 → still 1.000), and L0H1 alone
  suffices (remove L0H0+L0H3 → 1.000). ⇒ The program (i) hides a fully sufficient alternative mechanism and
  (ii) includes a head the model does not need. Likely cause: the objective is KL on the full output
  distribution; with L0H1 replaced by its constant, L0H0 delivers half the logit signal, and an extra path through
  L0H3 + MLP restores the logit scale (KL), although argmax never needed it.
- **pc (two identical token-match heads, either suffices):** final program (exp007, 2 QK edges, match 1.0) keeps
  both copies but as two ADDITIVE contributions (a1 → logits directly; a2 → MLP → logits); nothing marks them as
  interchangeable, so a reader would infer both are needed (AND), not OR. Across runs the choice varies: exp002
  kept only the planted copy L0H1 (+L0H3), exp001/004-007 kept both.
**Conclusion:** H7 failure mode CONFIRMED on planted ground truth. With two routes that each suffice, the
sufficiency-based decompiler either drops one route entirely (pa) or keeps both but presents them as jointly
required (pc), and can add components the model doesn't need. In neither case does the program reveal the true
OR structure. Motivates ICCD's redundancy-aware step (explicit OR-branches via sole-sufficiency / joint-necessity).
Caveats: one base model (case 24), one seed, default budgets; redundancy label depends on ablation type (zero vs mean).

---

## E003b — Path tests on more heads (test 1) (2026-11-29 ~19:30)
`scripts/h7_path_test_general.py` (any layer; per-source mean ablation of a head's q/k input; pos ablated by
averaging over positions). Logs: `runs/E003/logs/`, JSON: `runs/E003/h7g_*.json`.
- **Case 13 L0H0 / L0H1 (exhaustive):** remove position → agreement with model drops to 0.257 / 0.108, attention
  shifts 0.58 / 0.61; remove token → agreement 1.000, shift ~0.03. ⇒ both selectors are position-based, as the
  decompiled `select(q=pos, k=pos)` says (offsets q-1 / q+1 from E002). Decompiled mechanism CONFIRMED.
- **Case 103 L2H0 and case 2 L3H0 (50k sampled):** removing ANY source (tok, pos, every earlier head, every MLP)
  changes neither attention (shift 0.000) nor output. Cause: all inputs have fixed length 9, so the target
  position (swap partner / mirror index) is a constant permutation; its upstream computation (length → index) is
  input-independent, and input-resampling/mean ablation cannot touch a constant. ⇒ At fixed length, Tracr's
  "compute length → index → select" and "hard-coded position permutation" are INDISTINGUISHABLE on the data
  distribution — a concrete case of equivalent algorithms that differ only off-distribution (other lengths).
  Needs zero ablation or variable-length probes to separate (models were never trained on other lengths).
- **Case 103 L0H0, case 2 L0H0 (length heads):** removing tok/pos shifts attention (0.65 / 0.35) but no output
  effect — the length they compute is constant at fixed length, so the head is functionally idle on this data.

### X1 — case 13 label audit (2026-11-29 19:35)
Our output-class order ['constant','decreasing','increasing'] and token order [0,1,2,BOS,PAD] are identical to the
compiled tracr model's output/input encoders. InterpBench's training labels are argmax over that same output space
(`circuits_benchmark/benchmark/tracr_dataset.py:54-67`). ⇒ The increasing/decreasing swap is NOT our artefact; it is
in the published SIIT model, together with the previous-token tie-break. (Untested guess: trained on a different
version of the case program.) I2 fully resolved.
- **20:26 dense-parent cap.** Stage 2/3 runs from near-unpruned parents (frontier points at acc 1.0 such as the coef<0
  run: 277-1454 edges) ran at ~7 min per 50 steps on CPU (5-10 h each). Added a laptop-budget cap: skip frontier
  parents with edges > max(60, 4 x sparsest frontier edges at acc >= 0.9). Effect: 14, 7, 103 finished immediately
  from already-completed sparse runs — 14: 5 QK edges @ 0.991; 7: 10 @ 0.903; 103: 1 @ 0.99996.
  Not affected: 63 and 44 (no sparse stage-1 run reaches 0.9, so the full model is the only good parent); their stage-3
  runs from the 277-edge full model continue in the background (hours). 63 already has sparse stage-3 runs
  (0.966-0.969 @ 9 edges from a 89-edge stage-2 parent). Deviation from the original search: logged here.

### E002 collection results (2026-11-29 ~21:40), all programs in runs/E002/<model>/<chosen>/drasp_code.txt
| case | GT heads | kept heads | match | LoC | readable |
|---|---|---|---|---|---|
| 24 first occurrence | L0H0 | L0H0 | 1.000 | 4 | yes (all primitives) |
| 103 swap | L0H0, L2H0 | L2H0 | 1.000 | 4 | yes: fixed swap pattern (1→2,2→1,…,9→9); length head + index MLPs dropped (constant at length 9) |
| 13 / 13n trend | L0H0, L0H1 | same | 0.998 / 0.981 | 8 | mostly (shift selectors q-1/q+1 as rounded matrices + MLP) |
| 2 reverse | L0H0, L3H0 | L3H0 | 0.990 | 7 | partly: reversal pattern (1→9,…,9→1) but via token×pos Cartesian product, 330x330 matrix |
| 14 count 'a' | L0H0 | L0H0 + L0H3, L1H3 | 0.991 | 14 | no; L0H0 selector "uniform + special k==BOS" = Tracr SelectorWidth trick |
| 19 / 19n dedupe | L0H0 | L0H0 + 1-2 extra | 0.979 / 0.983 | 10-11 | no |
| 7 histogram | L0H0 | L0H0 + L0H2, L0H3 | 0.903 | 24 | no |
| 8 identity (control) | (MLP only) | 5 heads | 1.000 | 15 | no (search-budget artefact likely) |
| 53 (control) | (MLP only) | — | — | — | no stage-3 run ≥ 0.9 |
| 63, 44 count smaller/larger | L0H0 | running from full-model parents | | | |
Pattern: token-moving tasks → short programs with the correct heads; counting tasks → correct head + extra heads +
numeric matrices; fixed-length positional tasks (103, 2) → constant permutation in place of the documented
length→index computation (Result 3).

---

## E005 — Natural analogues of Result 2 (2026-11-29 ~22:00)
**E005a `scripts/head_necessity.py`:** are the extra (non-GT) heads kept by the decompiler needed by the real model?
(seq agreement with unmodified model; zero / mean ablation of the head's output)
- 19: extra L1H1, L1H2 → 1.000 / 1.000 (unneeded under both). Clean natural analogue of "program includes a head the
  model doesn't need".
- 14: extra L0H3 → 0.999/1.000; L1H3 → 0.001 (zero) / 1.000 (mean). 7: L0H2 → 0.001 / 0.999; L0H3 → 0.994 / 0.996.
  8 (identity): 4/5 extra heads break the model when zeroed, none when mean-ablated.
  ⇒ SIIT "inert" heads are inert in their input-specific content (mean ablation) but supply needed constant offsets
  (zero ablation). Circuit membership depends on ablation type (natural instance of the E004 zero-vs-mean effect).
**E005b `scripts/redundancy_scan.py`:** OR-redundant head pairs (each alone >= 0.99 agreement, both removed < 0.90).
- zero ablation: 14 (L0H3,L1H0), (L0H3,L1H2); 19 (L0H1,L0H3), (L0H2,L0H3); 8 (L1H0,L1H1). All among non-circuit heads.
- mean ablation: none in any of the 8 models (24, 13, 14, 7, 19, 8, 103, 2). No redundancy among circuit heads; 103 and 2 have none under zero ablation either.
⇒ Natural redundancy in SIIT models is constant-offset redundancy only, which optimal (constant) ablation absorbs by
design — NOT a natural analogue of "omits a working alternative route". Expected: SIIT trains non-circuit nodes inert,
suppressing backup routes. Natural test needs conventionally trained models with spare heads (cf. IOI backup heads).
**Next to strengthen Result 2:** (1) single-route control (plant only the position head; decompiler should keep it);
(2) measure program-vs-model intervention predictions directly; (3) conventionally trained models; (4) more bases/seeds.

### E004c — single-route control (2026-11-29 ~22:10)
`ib24ps`: case 24 with L0H0's attention replaced by the position-only self head (V/O kept, full scale); L0H1 untouched.
Verification (all 3^9 inputs): agreement with original 1.000, seq-acc 1.000, L0H0 self-attention 1.000; zero L0H0 →
0.026 (only route), zero L0H1 → 1.000. Question: does the decompiler keep the position head when it is the ONLY route?
If yes, its omission in `pa` is caused by redundancy, not by blindness to position mechanisms.

### E004b — seed / strength stability of the redundancy choice (2026-11-29 22:05)
`scripts/seed_sweep.py`: stage-1 pruning, seeds 0-4 x coef {1e-4, 1e-3}, planted models; layer-0 heads kept
(`runs/E004b/results.json`).
- pa: token head L0H0 kept 10/10; planted position head L0H1 kept 0/10; L0H3 always kept, L0H2 in 4/10.
  ⇒ the omission of the position route is SYSTEMATIC (not seed/strength noise).
- pc: 7 different head sets over 10 runs — {0,1}, {1,3}, {0,1,3}, {1}, {0,3}, {0}, {0,1,2}. ⇒ choice between identical
  copies is effectively ARBITRARY; sometimes original only, sometimes copy only, sometimes both.
### E004c interim — single-route control, first sparse run (exp002, coef 1e-3, acc 1.0, 30 edges)
Keeps L0H0 with k <- wpe (position selector, as planted; q <- wte is irrelevant since the planted query is constant and
absorbed into the OA constant). But value info is routed via originally inert heads L0H1/L0H2 (q,k,v <- wte) and L0H3;
6 heads total. Final stage-3 program pending.
### E004c final — single-route control (2026-11-29 22:08)
Chosen exp006 (2 QK edges, match 1.0): keeps the position head L0H0 as `select(q=pos, k=pos)` → aggregate(token) — the
planted mechanism — plus originally inert L0H1 (`select(token, token)`) and an MLP chain. Zero-ablating L0H1 in the
real ps model leaves seq-acc 1.000 → L0H1 is an unneeded component (G4 violation, same pattern as L0H3 in pa).
⇒ Position blindness ruled out: the decompiler keeps the position mechanism when it is the only route (3/3 stage-1
sparse runs + final program), and drops it in pa (10/10 runs) only when a second working route exists.

---

## E006 — Interchange relevance of layer-0 heads in planted model pa (2026-11-29 ~22:40)
`scripts/interchange_relevance.py 24pa50`: swap a head's output with its output on a random real donor input
(5 donor draws, all 3^9 inputs), alone and in contexts where other layer-0 heads are also swapped; share of sequences
whose answer changes when head h is swapped vs left unswapped. (`runs/E006/interchange_relevance_24pa50.json`)
| head | alone | max over contexts |
|---|---|---|
| L0H0 token route | 0.971 | 0.993 |
| L0H1 planted position route | 0.964 | 0.992 |
| L0H2 unused | 0.000 | 0.378 (with L0H0/L0H1 swapped) |
| L0H3 unused (kept by program) | 0.000 | 0.233 (with L0H0/L0H1 swapped) |
**Findings:** (1) under INTERCHANGE the two route heads are not "either suffices": a swapped head injects a wrong
(donor) token signal that overrides the intact route; each route head is relevant ALONE. ⇒ pa's program omits a head
(L0H1) whose single swap changes 96% of answers — a direct single-intervention G3 violation (Result 2 strengthened).
"Either suffices" holds under removal (zero ablation), not under interchange: redundancy is intervention-relative.
(2) L0H3 is irrelevant at single-edge level (E*_1) but relevant in joint contexts (E*_full) that never occur on real
inputs (dormant-pathway effect, Makelov et al.). ⇒ "L0H3 useless" holds only for the single-edge definition; correct
the PDF table. Under E*_full, L0H2 is also relevant and omitted by the program.
**Design decision (with Nathan):** target structure at the single-edge level (completeness + minimality w.r.t. E*_1,
cheap and exhaustive), approximate faithfulness (>= 1-ε, ε reported; default 90% for comparability with Huang et al.)
on outputs and single-edge interventions, and sampled + labelled joint interventions. Exact E*_full would blow up
programs with dormant pathways and is exponential to check.

---

## E007 — Huang et al.'s own models where every input is enumerable (started 2026-11-29 22:40)
**Selection (Nathan):** of the 48 released models, only formal-language (BCE / next-symbol) models whose language is
small or polynomially growing are exhaustively enumerable over the training range (len 1-50) incl. all position offsets
(0..150-len). Chosen 6: bce_tomita1 (1*, 50 strings), bce_tomita2 ((10)*, 25), bce_aastar ((aa)*, 25), bce_aaaastar
((aaaa)*, 12), bce_ababstar ((abab)*, 12), bce_tomita7 (0*1*0*1*, ~3e5 strings, ~3e7 with offsets). Excluded:
bce_abcde (~2e6 strings, ~2e8 inputs), all exponentially growing languages (Tomita 3-6, Dyck, ab_d_bc, 012_0_2) and all
non-formal tasks. String counts from brute-force membership counting (`belongs_to_lang`).
**Settings:** paper defaults for their LayerNorm models: linear_LN=True, lr_LN_var=0.1, split_mlps=True, length range
0-150 (`scripts/delineate.py --full_names 1 --paper_defaults 1`); our budgets + dense-parent cap + KL floor as before.
Baselines from the paper's cached values (tomita1/2 unigram acc 1.0 → near-trivial).
**Check:** `scripts/enumerate_check.py <exp>` runs original vs pruned program on every (string, offset) input with the
decompiler's BCE match rule (sign agreement of every vocab logit at non-EOS/PAD positions).

### E007 interim (2026-11-30 ~01:00)
- **LayerNorm-approximation failures measured:** bce_ababstar and bce_aaaastar — even the "keep every edge" stage-1 run
  (coef -1e-6, linear_LN=True) reproduces the model on only 0.78 / 0.68 of sampled inputs. The linear-LN assumption
  does not hold for these models, so the rewrite is unfaithful before any pruning; no program can reach 0.9 under
  the paper's settings. (Paper reports 9/14 formal languages decompiled; check its appendix for these two.)
- **Pipeline quirk (original decompiler):** when the pruned graph is empty, stages 2-3 skip training AND testing and
  copy the previous stage's metrics into output.json. Tomita1's "stage-3 acc 1.0" is stale: evaluating the stage-3
  model gives all-zero logits (stage 2/3 linear LN uses bias=False, leaving the LN bias to an output OA constant that
  is never trained for an empty graph) → 0% agreement. The stage-1 empty program (LN bias included) is the real one.
  `scripts/enumerate_check.py` now supports `--stage 1` and warns on empty stage-3 configs.
- **First exhaustive check:** bce_tomita1 stage-1 empty program (exp002): 6,275 / 6,275 (string, offset) inputs agree
  (all 50 strings len 1-50 x all offsets 0..150-len) → exactly faithful on the full training domain (G1 at 100%).
  Trivially so: next-symbol set for 1* is constant ({1, EOS}).

### E008 — Diagnosing the linear-LayerNorm assumption on paper models (2026-11-30 ~10:00)
`scripts/ln_variance_diag.py`, `scripts/ln_linearise_each.py` (exhaustive: all language strings len 1-50 x all offsets).
**Variance spread** (LN input variance over all (string, offset, position) points): ln_f max/min 21-45x in aastar,
aaaastar, ababstar. Share explained by absolute position: low except aastar L0.ln_1 (0.95); by position-within-string:
0.80-0.95 for ababstar/aastar ln_f, 0.72 for aaaastar L1.ln_1. Spread alone does NOT predict failure.
**Linearise one LN at a time (variance → its mean), exhaustive agreement:**
- aastar: all LNs 1.000; all together 1.000 (despite 21x ln_f spread).
- ababstar: only L0.ln_1 matters (0.964); all together 0.967 → passes 0.9 on the TRAINING range. The decompiler's 0.78
  came from pruning/evaluating on lengths up to 150 (3x training length) — length artefact.
- aaaastar: L1.ln_1 0.585, L0.ln_2 0.899, others >= 0.98; all together 0.567 → genuine, localised failure: the
  normalisation feeding layer-1 attention is part of the computation (its variance tracks position-within-string, an
  internally computed quantity).
**Implications / plan:** (1) rerun ababstar/aaaastar pruning with length_range [0,50]; (2) prototype SELECTIVE
linearisation: linearise an LN only if an exhaustive check shows it changes no (or < ε) answers; keep others as explicit
normalise nodes (exact, coarser). Fits the objective (no hidden approximation). Fallback: fine-tune LN away
(Heimersheim 2024 — reference to verify) at the cost of explaining a modified model.
- bce_tomita1 finished: chosen exp006 (stale empty stage 3); the real program is the stage-1 empty program, exhaustively
  exact (E007 interim).
- **bce_tomita2 finished (10:25):** chosen stage-3 exp006 (0 QK edges; stage 3 not tested in-run, metrics carried over, but
  its config is non-empty). Exhaustive check: stage-3 exp006 3,125 / 3,125 agree; stage-1 parent exp001 (2 edges)
  3,125 / 3,125 agree → exactly faithful on the full training domain (all 25 strings len 1-50 x all offsets).

---

## E009 — Selective LayerNorm linearisation, validation (2026-11-30)
First experiment with OUR modified decompiler (`IB_DECOMPILER=ours`, branch selective-ln, commit 449ad3b).
bce_aaaastar, stage 1, coef -1e-6 (keep everything), paper settings (linear_LN on, split MLPs, lengths 0-150) except
`ln_modes`: L0.ln_1, L0.ln_2, L1.ln_1, ln_f = frozen (each failed the exhaustive one-at-a-time check, E008);
L1.ln_2 = linear (passed). Result: **acc_match 0.999** (24,000 sampled inputs), 32 edges, vs **0.678** with the
original all-linear assumption at the same setting. ⇒ selective linearisation removes the approximation error that
blocked this model. Next: full coefficient search for aaaastar and ababstar with selective LN, then exhaustive check.

---

## E010 — I5 level A: intervention consistency of head-level programs (2026-11-30)
`scripts/i5_head_consistency.py`. Program = head set; heads outside it replaced by their mean output. For every head:
swap (3 donors) and mean-ablate, applied identically to program and network; agreement = share of (input, donor) pairs
with identical answers. ORIGINAL = heads kept by the original decompiler's chosen program; OURS = heads relevant at
δ = 1% by exact single swaps (`relevance.py`). Results: `runs/E010/i5_head_<model>.json`.
**Planted pa (19,683 inputs):** original {L0H0, L0H3}: clean 17.8%, mean over 16 interventions 15.1%, worst 0.1%
(ablate L0H0). Ours {L0H0, L0H1}: clean 100%, mean 80.6%, worst 19.3% (swap L0H0).
Notes: (1) the original's clean failure comes from this test's mean replacement of the dropped position-route head;
the decompiler's own learned constants avoid it → comparison is harsher on the original than its own semantics.
(2) OUR program fails when its own kept head is swapped: heads L0H2/L0H3 are irrelevant alone but matter once a
route head is perturbed (as E006 showed). ⇒ single-swap relevance (operational target, D3) is NOT sufficient for
interventional consistency; the formal G3 condition (outside edges inert jointly with program interventions) is
what's needed. Candidate fix: context-aware relevance — add any head whose swap changes answers when a kept head is
also swapped, iterate to a fixed point (|kept| x |others| pair swaps).

**All 9 models** (`runs/E010/`), split by intervention type. Swaps = interchange (values from real inputs; the class in
our formal target); mean ablations = off-distribution (informational only).
| model | program | heads | clean | swaps mean / worst | ablations mean / worst |
|---|---|---|---|---|---|
| 24 | both {L0H0} | 1 | 1.000 | 1.000 / 1.000 | 0.917 / 0.333 |
| 13 | both {L0H0,L0H1} | 2 | 1.000 | 1.000 / 0.999 | 0.981 / 0.879 |
| 14 | orig {L0H0,L0H3,L1H3} / ours {L0H0} | 3 / 1 | 1.000 / 1.000 | 1.000 / 1.000 both | 1.000 / 1.000 both |
| 2 | both {L3H0} | 1 | 1.000 | 1.000 / 0.999 | 0.937 / 0.000 |
| 103 | orig {L2H0} / ours {L0H0,L2H0} | 1 / 2 | 1.000 / 1.000 | 0.997/0.971 vs 0.918/0.022 | 0.917 / 0.000 both |
| 7 | orig {L0H0,L0H2,L0H3} / ours {L0H0,L1H1,L1H3} | 3 / 3 | 0.925 / 0.995 | 0.909/0.873 vs 0.978/0.918 | 0.929/0.887 vs 0.982/0.922 |
| 19n | orig {L0H0,L1H1} / ours {L0H0} | 2 / 1 | 0.860 / 0.006 | 0.697/0.020 vs 0.008/0.006 | 0.646/0.000 vs 0.006/0.000 |
| planted pa | orig {L0H0,L0H3} / ours {L0H0,L0H1} | 2 / 2 | 0.178 / 1.000 | 0.132/0.013 vs 0.800/0.193 | 0.169/0.001 vs 0.812/0.232 |
| planted pc | both {L0H0,L0H1} | 2 | 1.000 | 0.795 / 0.182 | 0.824 / 0.297 |
**Findings:**
1. POSITIVE: on natural models, under on-distribution swaps, compact head-level programs predict the network's response
   almost perfectly (24, 13, 14, 2: mean and worst >= 0.999), INCLUDING swaps that change ~100% of the network's answers
   (case 2 swap L3H0: network changes 99.99%, program agrees 99.9%; case 24 swap L0H0 likewise).
2. Under redundancy the original program fails badly (planted pa: 13% on swaps, 18% even clean under mean replacement);
   ours is much better (80%) but not complete: heads irrelevant alone (L0H2, L0H3) matter once a kept head is swapped
   (context dependence, E006) → need a G3 "context closure".
3. Single-swap relevance with δ can break plain behaviour: case 19n, ours {L0H0} → 0.6% clean agreement — many heads
   each below δ are jointly essential. The joint-effect check of D3 must be ENFORCED when building a program.
4. Including a marginal head (103 L0H0, 2.9% effect) without its mediating context makes the program over-react to its
   swap (worst 0.022 vs original 0.971) → inclusion should be driven by the consistency check itself, not a threshold.
5. Mean ablations: no compact program predicts a broken network's outputs (worst ~0 on 2, 103, 19n) — consistent with
   restricting G2 to interchange interventions (formal target).
**Next (E011):** build programs by closure: start from E*_1(δ); add heads until (a) clean agreement >= 1-ε (joint check),
(b) for every kept head k and dropped head j, swapping j alongside k changes answers on < δ (context closure);
re-measure consistency; report program sizes.

---

## E011 — Closure-built head-level programs: intervention consistency vs size (2026-11-30)
`scripts/e011_closure.py` (δ = 1%, ε = 1%, 3 donors; heads outside a program replaced by mean output). Construction:
single-swap relevant heads → joint check (clean >= 99%) → context closure (each kept head's swap agreement >= 99%;
add the dropped head that most improves the worst one) → minimality pass. Results: `runs/E011/closure_<model>.json`.
| model | heads | original: n, swap mean/worst | single-swap: n, swap | closure: n, clean, swap mean/worst, ablate mean/worst |
|---|---|---|---|---|
| 24 | 8 | 1, 1.00/1.00 | 1, same | 1 (unchanged), 1.000, 1.000/1.000, 0.917/0.333 |
| 13 | 8 | 2, 1.000/0.999 | 2, same | 2 (unchanged), 1.000, 1.000/0.999, 0.981/0.879 |
| 14 | 8 | 3, 1.000/1.000 | 1, same | 1 (unchanged), 1.000, 1.000/1.000, 1.000/1.000 |
| 2 | 16 | 1, 1.000/0.999 | 1, same | 1 (unchanged), 1.000, 1.000/0.999, 0.937/0.000 |
| 7 | 8 | 3, 0.909/0.873 | 3, 0.978/0.918 | 7, 1.000, 1.000/0.999, 1.000/0.999 |
| 19n | 8 | 2, 0.697/0.020 | 1, 0.008/0.006 | 7, 1.000, 1.000/1.000, 0.998/0.983 |
| 103 | 12 | 1, 0.997/0.971 | 2, 0.918/0.022 | 12 (all), 1.000, 1.000/1.000, 1.000/1.000 |
| planted pa | 8 | 2, 0.132/0.013 | 2, 0.800/0.193 | 8 (all), 1.000, 1.000/1.000, 1.000/1.000 |
| planted pc | 8 | 2, 0.795/0.182 | 2, 0.795/0.182 | 8 (all), 1.000, 1.000/1.000, 1.000/1.000 |
Closure trajectory (worst kept-head swap agreement as heads are added), e.g. pa: 2 heads 0.19 → 3: 0.24 → 4: 0.33 →
5: 0.49 → 6: 0.66 → 7: 0.81 → 8: 1.00; 103: 2 heads 0.02 → ... → 9: 0.92 → 12: 1.00. At a 90% tolerance instead of 99%:
7 → 3 heads, 19n → ~6, 103 → ~9, pa/pc → 8.
**Findings:**
1. Non-redundant natural models (24, 13, 14, 2): compact programs (1-2 heads) are exactly intervention-consistent; the
   closure adds nothing. The main causal claim holds cleanly at head level.
2. Where behaviour under perturbation is distributed (planted pa/pc, 7, 19n, 103), exact consistency under swaps of
   kept heads requires (nearly) the whole network: heads with no clean-input effect shape the network's response once a
   main head is swapped. The original decompiler's compact programs miss this (pa 13%, 19n 70%, 7 91% mean swap
   agreement).
3. ⇒ Compactness and interventional faithfulness trade off. The honest output is a size-vs-intervention-consistency
   curve (the closure trajectory), not a single program — the interventional analogue of the decompiler's
   size-vs-behaviour Pareto frontier. Caveats: head-level granularity (path-level / D-RASP programs may be more compact
   for the same consistency → level B); results depend on ε.

## E012 — I5 level B v1: intervention consistency of the decompiler's actual program (2026-11-30)
**Question.** Does the decompiler's real pruned program (stage-3 path graph + its learned OA constants, the object the
D-RASP code is written from) respond to head swaps the way the network does? (Level A, E010/E011, used head sets
inside the network instead.)
**Method.** `scripts/e012_levelB.py`. Program = `PruningModelWithHooksForQK(config_iter2, oa_vecs)` of the chosen
E002/E004 run. For each network head h and 2 donor permutations: network swap of h's output (TL forward); program swap of
every program activation created by h (`attn_output-l-h-*`) with the program's own donor value, downstream recomputed;
no program path through h → program predicts no change. Agreement = share of inputs with identical answers at all
positions. Models: 24, 13, 14, 2, 24pa50, 24pc50, 7, 19n, 103. Output `runs/E012/levelB_<model>.json`.
**Expectation.** Close to E010's ORIGINAL column where the program is clean-accurate; planted pa fails (dropped route).
**Results.**
- 24: program = {L0H0}; clean agreement 1.0; every swap 1.0 (L0H0 swap changes the network on 99.99% of inputs and the
  program predicts each change).
- Full run (2 donors; agreement = same answer at every position):

| model | program heads | clean | swap mean | swap worst | notes |
|---|---|---|---|---|---|
| 24 | L0H0 | 1.000 | 1.000 | 1.000 | exact |
| 2 reverse | L3H0 | 0.990 | 0.990 | 0.989 | = clean |
| 103 swap | L2H0 | 1.000 | 0.997 | 0.972 | worst = omitted L0H0 (network change 2.8%) |
| 13 trend | L0H0, L0H1 | 0.959 | 0.958 | 0.953 | = clean (clean counts None positions the decompiler does not score) |
| 14 count | L0H0, L0H3, L1H3 | 0.992 | 0.972 | 0.936 | **spurious** L0H3 (net 0%), L1H3 (net 0.01%) |
| 7 histogram | L0H0, L0H2, L0H3 | 0.903 | 0.836 | 0.622 | spurious L0H2/L0H3 (net 0.2/0.4%); omits L1H1 (net 6.4%); L0H0 response wrong (0.62) |
| 19n dedupe | L0H0, L1H1 | 0.983 | 0.864 | **0.016** | **spurious** L1H1 (net 0%) |
| 24pa50 | L0H0, L0H3 | 1.000 | 0.757 | 0.021 | omits route L0H1; L0H0 response wrong (as E010) |
| 24pc50 | L0H0, L0H1 | 1.000 | 0.773 | 0.085 | copies treated as jointly required |

## E012b-f — Spurious dependence: program heads the network ignores (2026-11-30)
**Definition.** A program head whose swap changes < δ=1% of the network's answers but whose program-side swap makes the
program disagree with the network. Found in 3/7 natural models (14, 7, 19n). Scripts `e012_spurious14.py`,
`e012_spurious14_routes.py`, `e012_repair.py`, `e012_attn_routes.py`, `e012_value_decomp.py`, `e012_backup19n.py`;
outputs `runs/E012/{spurious14,spurious14_routes,repair_*,attn_*,valuedecomp_*,backup19n}.json`.
- Ruled out: learned per-path LayerNorm scales (all LN_var = 1.0 in 14, 7, 19n); value-source cancellation inside the
  network head (network L1H3 of 14 and L1H1 of 19n draw ~99% of their logit variance from MLP0, same as the program).
- **Cause 1, attention leak (14).** Network L1H3 attends 97% to BOS (≈ no-op; swap moves logits 2.5 vs median margin 92).
  Program L1H3's QK is rebuilt from L0H3·L0H3 only: 9.9% of attention leaks onto tokens (network 2.7%), importing the
  MLP0 count signal; swap moves program logits 75 vs margin 66 (network units, × temperature 9.23). Flips concentrate at
  counts 6-7 (14-25%). Repairs: L1H3 replaced by its mean → clean 0.990→1.000, swap flips 6.9%→0; L1H3 given the
  network's attention → same. Removing L0H3+L1H3 (repair_14): clean 0.9917→0.9999, swap worst 0.936→0.9998.
- **Cause 2, natural hidden backup (19n).** Program L1H1 attention = network's (BOS 0.795 both). Removing L1H1 from the
  program: clean 0.983→0.115 (load-bearing). Network: swap L1H1 changes 0% with all heads; 0.2% with L1H0 mean-ablated;
  51.8% with L1H2 ablated; **94.6% with L1H0+L1H2 ablated** (accuracy still 100%). So L1H0+L1H2 jointly back up L1H1;
  the program dropped them. E011 closure added exactly L1H2, L1H0 to fix L1H1's swap (0.03→0.35→0.997). The E005b pair
  scan (joint *removal* breaks answers) cannot see this: removal breaks nothing, only swaps do.
- **7 (mixed).** L0H2/L0H3 attention close to the network's; removing them: clean 0.903→0.758 (partly load-bearing).
**Conclusion.** The single-swap relevance check flags both kinds, but the right repair is opposite (remove a leaking head;
add the backups of a hidden-backup head); only running the intervention on the program distinguishes them → the
consistency test must be inside the construction loop (pipeline D13). Updates Result 2: hidden backups do occur naturally.

## E013 — I5 level B v2: intervention consistency of the READABLE program (planned 2026-11-30, before running)
**Question.** Does the D-RASP program a person reads (pruned graph + converted MLP lookup tables + named attention /
logit primitives, i.e. `drasp_code.txt`) respond to interventions like the network? v1 (E012) tested the numeric
pruned program; primitive matching was accepted on clean accuracy only (e.g. case 14: 0.99146 → 0.9915).
**Program.** The decompiler's own primitive execution (`primitives_attention_forward`, `logits_primitives_hook.lm_head_hook`,
primitives reloaded with `run_pretty_example.get_primitives_in_classes`). Its variables are computed symbolically along
paths (`show_heatmap.get_product_for_one_side_multi_source`): one-hot token/position, attention weights, MLP lookup tables.
**Interventions.**
- Test 1 (head level, comparable with v1): swap head h in the network; in the program replace every path variable that
  passes through h (`attn_output-l-h-...`) with its value on the donor input.
- Test 2 (variable level, G2 proper): for each program variable — aggregate `attn_output-l-h-<src>` (a D-RASP
  `aggregate` line) and MLP variable `mlp-l` — swap only that variable in the program; in the network swap the matching
  component: head h's output part coming from source path <src> (exact path decomposition, no LayerNorm), resp. MLP l's
  output.
- Both: 2 donor permutations, all inputs; agreement = same answer at every position. Sanity check: clean agreement must
  reproduce the post-processing `acc_match after`.
**Models.** 24, 13, 14, 2, 7, 19n, 103, 24pa50, 24pc50 (where primitives exist).
**Expectations.** v2 ≈ v1 where primitives are exact (24, 103); possible divergence where primitives are approximate
(counting tasks); case 14's leak may shrink or grow depending on the named select primitive.
**E013 results (2026-11-30).** `runs/E013/levelB2_<model>.json`; sanity checks `runs/E013/checks_{103_L2H0,2_L3H0}.json`.
Program clean agreement reproduces the decompiler's reported post-primitive acc_match on every model (loader correct).
Sanity: donor = base changes nothing (program and network, every variable); swapping all value sources of a head in the
network reproduces the whole-head swap exactly (mismatch 0.0).

| model | clean v1 / v2 | head-swap mean v1 / v2 | head-swap worst v1 / v2 | variables OK (≥ clean − 5 pts) | failing variables |
|---|---|---|---|---|---|
| 24 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1/1 | - |
| 103 | 1.000 / 1.000 | 0.997 / 0.997 | 0.972 / 0.972 | 2/3 | attn_output-2-0-wte |
| 2 | 0.990 / 0.990 | 0.990 / 0.990 | 0.989 / 0.989 | 1/6 | mlp-0, mlp-1, mlp-2, attn_output-3-0-mlp-1, attn_output-3-0-mlp-2 |
| 13 | 0.959 / 0.972 | 0.958 / 0.972 | 0.953 / 0.969 | 3/4 | mlp-0 |
| 14 | 0.992 / 0.992 | 0.972 / 0.967 | 0.935 / 0.899 | 2/6 | attn_output-0-0-wte, attn_output-0-3-wte, mlp-0, mlp-1 |
| 19n | 0.983 / 0.972 | 0.864 / 0.855 | 0.016 / 0.019 | 2/4 | attn_output-1-1-mlp-0, mlp-1 |
| 7 | 0.902 / 0.875 | 0.836 / 0.852 | 0.622 / 0.769 | 4/7 | attn_output-0-0-wte, attn_output-0-0-wpe, mlp-0 |
| 24pa50 | 1.000 / 1.000 | 0.757 / 0.757 | 0.021 / 0.021 | 2/4 | attn_output-0-0-wte, mlp-0 |
| 24pc50 | 1.000 / 1.000 | 0.773 / 0.757 | 0.085 / 0.019 | 0/3 | all |

- Head level: naming the parts changes little; v2 inherits v1's failures (19n L1H1, planted) and shifts some numbers
  (14 worst 0.935→0.899 at L0H3; 7 worst 0.622→0.769).
- Variable level: 17/38 variables respond like their network counterpart; 8/9 programs have at least one failing
  variable (only 24 is fully consistent).
- Main mechanism (103, 2): **the program names the wrong carrier of the information.** 103: the program writes the fetch
  head as `aggregate(v=token)` (path attn_output-2-0-wte). In the network, swapping L2H0's direct token-embedding part
  changes 0% of answers; swapping its MLP0-sourced part alone changes 48%; all sources together 99.95% (= head swap). The
  network reads a re-encoded copy of the token (and jointly several copies); the program's variable is tied to the raw
  embedding path. Reverse (2): the fetch head L3H0's network inputs that matter are MLP1 (19.6%) and MLP2 (6.0%), not
  MLP0 (0.05%); the program routes everything through its MLP0 table (program change ~100% when mlp-0 swapped, network
  0.45%). Same information, different path: indistinguishable by behaviour, distinguishable by interventions on paths.
**Conclusion.** Head-level claims of the readable programs mostly hold where v1 held; variable-level claims as written
(each variable = one path) fail whenever the network keeps the same information on several paths (raw embedding +
MLP re-encodings), which is the normal situation in deeper models. H10.

## E014 — Path-level relevance checker: build and validation (planned 2026-11-30, before running)
**Goal.** Pipeline step 6 at path granularity (restated goal, item 3): find which network paths the model actually
uses, in the decompiler's own path naming, so the construction can map each program line to the right path(s).
**Method** (`src/ibdecomp/path_relevance.py`, no-LayerNorm InterpBench models, exact decomposition):
- Consumers: each head's q, k and v inputs, each MLP's input, the unembedding (lm_head).
- Level 1 — edges: (consumer, first-order source), sources = token emb, position emb, each earlier head's whole output,
  each earlier MLP (constants excluded). Swap = replace that source's contribution in the consumer's input by its value
  on a donor input; everything downstream recomputed (path patching).
- Level 2 — paths: every relevant edge whose source is a head g is split into g's value sources (path-specific swap of
  the component of g's output that came from source s, as seen by the consumer), recursively along relevant splits.
  Path names follow the decompiler ("attn_output-2-0-mlp-0").
- Relevance: change fraction over (input, donor) pairs > δ = 1%; 5 donor orders; early exit once decided.
**Validation.**
- V1 identity: donor = base changes nothing. V2 completeness: swapping all sources of all three inputs of a head =
  head swap; swapping all children of a path = swapping the path. V3 head-level consistency vs `relevance.py`.
- V4 known facts: 103 (L2H0 value ← MLP0 relevant, ← token emb not, E013); 19n (L1H1 edges irrelevant alone, E012);
  24 (L0H0 value ← token emb); planted pa (both route heads relevant into the output, E006).
- V5 comparison with the decompiler's chosen programs: share of its paths that are relevant (precision) and share of
  relevant paths it contains (recall).
**Models.** 24, 103, 13, 14, 2, 7, 19n, 24pa50, 24pc50. Runtime recorded.
**E014 case 24 (2026-11-30).** Validation exact: V1 identity 0.0; V2a all-sources = whole-input swap (mismatch 0.0 on 4
consumers); V2b children = parent (0.0). Unanchored search flagged 7 extra paths into inert heads L1H1-L1H3 (exact:
L1H2.k ← MLP0 77%, L1H2.v ← MLP0 43%, L1H1.v 42%, L1H1.k 15%, L1H3.v 5%) whose whole-output swaps change ≤ 0.2% →
anchored search adopted (D14). Anchored result: relevant nodes L0H0, MLP0; paths L0H0.{q,k,v} ← wte (99.9 / 96.9 /
99.6%), lm_head ← attn_output-0-0-wte (99.96%), **lm_head ← mlp-0 (98.5%)**, mlp-0 ← attn_output-0-0-wte (2.1%).
Decompiler program: 4/4 paths relevant, but no MLP: the network's answer needs MLP0 and L0H0's direct path jointly
(swapping either changes ~99%); the program, exact on real inputs, would predict no change for an MLP0 swap. Earlier
tests (level A, v1, v2) never swapped network MLPs absent from the program, so this G3 gap was invisible.
**E014b inert vs redundant (2026-11-30).** D14's single-node anchoring dropped 19n's backup heads (paths
lm_head ← attn_output-1-0-mlp-0 81%, ← attn_output-1-1-mlp-0 9.7% excluded). Joint whole-output swap of the
individually irrelevant candidate nodes separates the cases: 24 {L1H1, L1H2, L1H3} jointly 0.0% → inert; 19n
{L1H0, L1H1} jointly 49.9% → backup group (cf. E012f, L1H1 ⟂ {L1H0, L1H2}). D14 revised (pipeline.md).
`scripts/e014_groups.py`, `runs/E014/groups_*.json`.
**E014 model 103 (2026-11-30).** Relevant nodes alone: L0H0, L2H0. MLP0 and MLP1 each change 0.23% when swapped
whole, but **jointly 99.2%** → backup pair found automatically by `e014_groups.py`. Mechanism: self-repair — with MLP0
swapped, MLP1 (reading the token embedding) re-derives the base token, and vice versa. Path evidence: L2H0.v ← mlp-0 49%,
lm_head ← attn_output-2-0-mlp-0 82% (excluded under single-node anchoring; kept under the revised D14). Explains E013's
"wrong carrier": the token reaches the fetch head as two redundant MLP copies, not via the raw embedding (0%). Second
natural backup circuit (after 19n), here between MLPs. The decompiler's program: 1 of its 6 paths relevant.

## E015 — A readable LayerNorm primitive? Scale as a small lookup table (planned 2026-11-30, before running)
**Question.** Can a LayerNorm that must not be linearised be written as a readable line,
`s = norm_scale(v)` followed by `x_n = layernorm(x, scale=s)`, where v is one or two program variables? Tier 1 =
constant (the decompiler's linear LN); tier 2 = small table; tier 3 = frozen network scale (E009, exact, not
self-contained).
**Model.** bce_aaaastar (paper model). In E008, linearising L1.ln_1 alone dropped exhaustive agreement to 0.585 and
L0.ln_2 to 0.899. With all four failing LayerNorms frozen, agreement was 0.999 (E009).
**Data.** As E008: all language strings of length 1-50 × all position offsets.
Record the true scale s = 1/√(var + ε) of every LayerNorm at every (input, position).
**Candidate tables.** Each table maps a key to the mean of s over the data with that key. Keys:
- constant (= tier 1);
- start-token flag (position 0 or not);
- position within the string j, which equals the count of a's so far;
- j mod 4;
- absolute position id o + j;
- offset o;
- pairs (j mod 4, start flag) and (j, o);
- string length n: diagnostic only, since a causal model cannot know it at position j.

Report for each: R² of s and table size.
**Behaviour.** Replace the culprit LayerNorm's scale by the table value (all other LayerNorms exact) and measure exhaustive
agreement with the network, as in E008. Then replace all four failing LayerNorms by their best small table together
(L1.ln_2 linear, as in E009).
**Readable** = a table over one variable, or over two variables with few cells, that keeps agreement ≥ 0.99.
**Expectation.** E008 found that position-within-string explains 0.72 of L1.ln_1's variance. So j or j mod 4 should
carry most of s; whether the remainder matters for answers is the open question.
**E015 criterion refined (2026-11-30):** a table counts as self-contained only if its key is computed by the program
(absolute position: an input, fine; count / count mod 4: only if the decompiled program has a variable carrying it).
If a count-keyed table works, follow-up: check the decompiled aaaastar program for such a variable.
**E015 results (2026-11-30)** — `runs/E015/ln_table_aaaastar.json`; 1,500 inputs (all language strings 1-50 × offsets).

Culprit L1.ln_1, exhaustive agreement when its scale comes from a table (other LayerNorms exact):

| table key | cells | agreement |
|---|---|---|
| constant (= linear LN) | 1 | 0.572 |
| **start-token flag** | **2** | **0.965** |
| j mod 4 (BOS separate) | 5 | 0.965 |
| j (count so far) | 49 | 0.964 |
| absolute position | 151 | 0.561 |
| (j, offset) | 6,147 | 1.000 |

The learned table: BOS 3.77, other positions 8.29-8.51.

L0.ln_2: constant 0.877, start flag 0.927, j 0.929, absolute position 0.939; none reaches 0.99.
All four failing LayerNorms replaced by small tables together: 0.53-0.56, no better than all-linear (0.56); the errors
compound.

**Conclusion (partial).**
- One readable fact accounts for most of the damage: the start token is normalised by a different scale (3.77 vs
  about 8.4). A 2-cell `norm_scale(is_start)` lifts the culprit LayerNorm alone from 57% to 96.5%.
- No small table reaches 99%, and jointly the small tables fail.
- The rest of the scale depends on (count, absolute position) jointly: R² ≈ 0.2 for count alone, 0.73 for absolute
  position alone, 1.0 only for the full 6,147-cell table.
- So a readable, self-contained LayerNorm is not yet achieved for this model.

**Next candidate (structured form).** If the position and content parts of the residual are nearly orthogonal,
Var(h) ≈ f(absolute position) + g(count), plus a BOS term. That is two 1-D curves instead of a 2-D table. Fit it by least
squares and test agreement (E015b).
**E015 follow-up: fully self-contained settings (2026-11-30).** Tolerance clarified with Nathan: the project bar is 90%
(D0), not 99%. The problem LayerNorm with the 2-cell start-token table (others exact) passes at 96.5%. But with **no
LayerNorm using the network's scale**, every setting tried fails (exhaustive agreement):
- all constant (= the decompiler's linear LayerNorm): 0.560;
- L1.ln_1 start-table, others constant: 0.549;
- L1.ln_1 + L0.ln_2 start-tables, others constant: 0.518;
- start-tables on all: 0.535.

`scripts/e015_joint.py`, `runs/E015/joint_selfcontained.json`.

Hypothesis "tables fitted to the network's scales mismatch once upstream LayerNorms are approximated" → **refit in
forward order on the program's own residual**: 0.549 / 0.528 / 0.467 / 0.541 — no better.
`scripts/e015_sequential.py`, `runs/E015/sequential_selfcontained.json`.

**Conclusion.** In aaaastar the LayerNorm scale is algorithmic, not nuisance. It carries position-within-string ×
absolute-position information that the computation uses (cf. E008: it tracks an internally computed quantity). A small
table fixes one LayerNorm only while the others stay exact. A self-contained readable LayerNorm is therefore **not
achieved** for this model. Options:
(a) an explicit 2-variable scale table, exact but 6,147 cells, i.e. unreadable;
(b) a compact structured form (E015b, additive variance in position and count; previously skipped);
(c) report aaaastar as a case where LayerNorm is part of the algorithm and the program must express it.

## E015b — LayerNorm scale as two 1-D curves (planned 2026-11-30, before running)
**Form.** For each LayerNorm, the input variance at a non-BOS position is modelled as
v ≈ f(absolute position) + g(j), where j is the position within the string (= count so far); BOS gets its own constant.
Equivalently, s = 1/√(f(pos) + g(j) + ε).
Variant: log v ≈ F(pos) + G(j), i.e. a multiplicative scale.
About 200 parameters per LayerNorm (151 + 49 + 1), readable as two plotted curves.
Self-contained: the absolute position is an input; j is a quantity the program must compute (checked if this works).
Fit by least squares on one-hot designs.
**Fits.**
(i) to the network's variances;
(ii) sequential: in forward order, on the program's own residual with earlier LayerNorms already approximated.
**Tests (exhaustive, as E015).**
- the problem LayerNorm alone;
- all LayerNorms structured (self-contained), for both fits and both variants;
- structured for the four failing LayerNorms, constant for L1.ln_2.

**Pass:** a self-contained setting ≥ 0.90, the project tolerance.
**E015b results (2026-11-30)** — `runs/E015/curves.json`. Exhaustive agreement, with the R² of the scale fit for each
LayerNorm:

| setting | additive v | log-additive v |
|---|---|---|
| problem LN only (others exact) | 0.974 | 0.977 |
| ALL curves, network fit (self-contained) | 0.681 | 0.844 |
| ALL curves, sequential fit (self-contained) | 0.823 | **0.871** |
| 4 failing curves + L1.ln_2 constant, sequential | 0.817 | 0.817 |

Best self-contained setting: log-additive curves (s = exp(−(F(pos) + G(j))/2)), fitted in forward order. 0.871, up from
0.56 for the linear LN, but below the 0.90 tolerance. Weakest fits: L0.ln_2 (R² 0.68), L1.ln_2 (0.49), ln_f (0.52).
The scale has a position × count interaction that two additive curves miss. Possible last step: add a rank-1
interaction term u(pos)·w(j), giving 3 curves and about 400 parameters.
**E015c plan (2026-11-30, before running).** Log variance ≈ F(pos) + G(j) + u(pos)·w(j): two curves plus one rank-1
interaction, i.e. three 1-D curves per LayerNorm, about 400 parameters. Weighted alternating least squares on
(pos, j) cell means, starting from the additive fit. Same tests as E015b (network fit and sequential fit; all
LayerNorms; problem LayerNorm alone). Pass: a self-contained setting ≥ 0.90.
**E015c/d results (2026-11-30).** `runs/E015/{interaction,interaction_culprit,hybrid}.json`.
- **Three curves** (F(pos) + G(j) + u(pos)·w(j)) improve the fits markedly: R² for L0.ln_2 0.70 → 0.91; ln_f 0.52 → 0.73.
  Self-contained agreement does not improve: network fit 0.826, sequential 0.865. Fit R² is not the binding constraint.
- **Culprit diagnostic** (sequential curves everywhere, one LayerNorm restored to a true normalisation of the
  program's own residual): L1.ln_1 → **0.990**; L0.ln_2 → 0.977; L0.ln_1 → 0.917; L1.ln_2 → 0.882; ln_f → 0.861.
  The problem LayerNorm needs its exact scale at decision-critical inputs.
- **Key point.** "Restored" here means L1.ln_1 normalises the program's own residual: s = 1/√(var(own residual) + ε),
  computed by the program itself. It is self-contained, with no side input. This is the "explicit normalization_factor"
  idea (discussion with Nathan), applied only where the scale is algorithmic.
- **Self-contained hybrids**, L1.ln_1 = normalise(own residual), others fitted in order:

| other LayerNorms | agreement |
|---|---|
| constants | 0.829 |
| 2-cell start-token tables | 0.895 |
| 3-curve tables | **0.990** |

**Conclusion.**
- A self-contained program passes the 90% tolerance when the one algorithmic LayerNorm is an explicit normalisation line
  (`s = norm(x)`, reading the variables present at that position) and the others are 3-curve scale tables.
- The cheapest version, start-token tables elsewhere (2 numbers each), is at the edge: 0.895.

Caveats.
- Tested on the unpruned program (all paths kept). After pruning, "own residual" lacks the pruned parts, so this must be
  re-checked on pruned programs.
- The count variable j used by the tables must be computed by the program.

## E015e — LayerNorm absorbed into context-free lines: smallest declared inputs (planned 2026-11-30, before running)
**Principle (D15).** A LayerNorm's scale is folded into the tables of the lines that read it. Those lines declare the
variables V on which the scale depends. Behaviourally this equals giving the LayerNorm a scale table keyed on V. The
cost is the extra table size (cells of V).
**Ladder of declared inputs** (cells): constant (1) < start flag (2) < j mod 4 + start (5) < j (49) < absolute position
(151) < (j mod 4, position) (≈600) < (j, position) (exact, ≈6,100).
**Procedure.**
- Start with every LayerNorm on the exact (j, position) table (self-contained and exact by construction).
- Then, least important LayerNorm first, lower each one to the smallest rung that keeps exhaustive agreement ≥ 0.90.
  The others stay at their current rung. All tables are fitted in forward order on the program's own residual.
- Report each LayerNorm's final V, total cells, and agreement.

Model bce_aaaastar, all strings 1-50 × offsets.
**Self-containment.** Position is an input; j (count so far) and j mod 4 must be computed by the program, to check if used.
**E015e results (2026-11-30)** — `runs/E015/absorb_greedy.json`. Greedy descent; tolerance 0.90; tables fitted in
order on the program's own residual (self-contained). All LayerNorms on (j, position) tables: 1.000.

| LayerNorm | smallest declared inputs | cells | agreement after the step |
|---|---|---|---|
| L1.ln_2 | constant | 1 | 1.000 |
| ln_f | constant | 1 | 1.000 |
| L0.ln_1 | constant | 1 | 0.988 |
| L0.ln_2 | (j mod 4, position) | 735 | 0.990 |
| L1.ln_1 | (j, position), exact | 6,147 | 0.990 |

Rejected rungs:
- L0.ln_2: constant 0.83, start flag 0.88, j mod 4 0.88, j 0.88, position 0.86.
- L1.ln_1: constant 0.53, start flag 0.73, j mod 4 0.75, j 0.76, position 0.56, (j mod 4, position) 0.83.

**Conclusion.**
- Context-free, self-contained and faithful is achieved at 99%: three LayerNorms are plain constants.
- The readability cost is concentrated in two lines that must declare (count, position) as inputs; 6,885 cells in total.
- The problem LayerNorm's scale needs the full count × absolute-position table. Its decision-critical information is
  not captured by count mod 4 or by position alone.
- Since position = offset + j, it depends on the offset. The task itself is offset-invariant, so this is the network
  using its position embeddings in a way that interacts with the count.
- Open: is the offset-dependence compressible (e.g. smooth in offset) without losing the decision-critical points?

## E015f — LayerNorm scale as a small linear regression (planned 2026-11-30, before running)
**Form.** log scale = β·features(count j, position), for the two LayerNorms that need declared inputs (L0.ln_2, L1.ln_1).
The other three LayerNorms are constants (E015e). The BOS position is handled by a start-flag feature. The line stays a
fixed function of its declared inputs (D15).

**Feature ladder** (cumulative; coefficients per LayerNorm incl. intercept):

| step | adds | coefficients |
|---|---|---|
| F1 | start flag | 2 |
| F2 | + [j mod 4 = 1, 2, 3] | 5 |
| F3 | + pos, pos², pos³ | 8 |
| F4 | + j, j² | 10 |
| F5 | + pos·[j mod 4 = r] | 13 |
| F6 | + pos·j | 14 |

**Fits.**
(a) OLS on the log variance, sequential (each LayerNorm fitted on the program's own residual, forward order).
(b) The same features, coefficients fitted to the network's outputs: Adam on BCE between the program's and the
network's logits through the rest of the model; initialised from (a).

**Report.** Exhaustive agreement vs number of coefficients; the coefficients of the smallest passing model.
**Pass.** ≥ 0.90; then line-level swap check of j and position on that model.
**E015f/g results (2026-11-30)** — `runs/E015/{regression,regression_diag,phase_keys}.json`.

**Linear regression, feature ladder** (both LayerNorms; agreement, OLS / behaviour-fitted):

| coefficients | OLS | behaviour-fitted |
|---|---|---|
| 2 | 0.404 | 0.541 |
| 5 | 0.422 | 0.653 |
| 8 | 0.429 | 0.641 |
| 10 | 0.428 | 0.658 |
| 13 | 0.425 | 0.659 |
| 14 | 0.428 | 0.657 |

The plateau is about 66% for behaviour fits. OLS on log variance sits below the constants, because averaging on the
log scale biases the fitted scale.

**Where the regression fails.**
- The first wrong token is almost always at a decision position (j = 4, 8, 12, …).
- Agreement falls with length: 0.88 at n = 4, 0.52 at n = 48.
- The network's margins are not small there: median |logit| 5.7 at decision positions vs 6.2 elsewhere, flat in depth.
- So the scale itself carries decision-relevant information in a pattern that is not a smooth function of
  (count, position).

**Phase keys** (L0.ln_2 and L1.ln_1, others constant, sequential):

| key | cells | agreement |
|---|---|---|
| (j mod 4, pos mod 4) | 20 | 0.628 |
| (j mod 4, offset mod 4) | 20 | 0.628 |
| (j mod 4, pos mod 8) | 40 | 0.632 |
| (j, pos mod 4) | 196 | 0.813 |

**Conclusion for aaaastar.** No small readable form found: constants, 2-5-cell tables, 1-D curves, 3-curve fits, 14-term
regressions and phase keys all fail. The best small option is (j, pos mod 4) at 196 cells and 0.81. The faithful
context-free self-contained program needs the full (count × position) table in one line (E015e, 0.99). LayerNorm is part
of the algorithm in this model. A reportable negative result; the open question is what the table encodes.
**E014 final (2026-11-30), all 9 models** (`runs/E014/summary.json`). "Decompiler relevant" counts the program's paths
whose single swap matters. Paths reading only the position embedding cannot be tested by swaps: all inputs share
positions, so these count as untested, not junk (e.g. all 4 non-relevant paths of trend).

| model | decompiler paths relevant | relevant paths missing from the program | backups |
|---|---|---|---|
| 24 | 4/4 | MLP0 → output (98.5%), L0H0 → MLP0 | — |
| 13 trend | 7/11 (4 position-only) | none | — |
| 14 count | 4/18 | none | inert L1 heads |
| 19n dedupe | 5/12 | none at single level | L1H0+L1H1 group (49.9% jointly) |
| 103 swap | 1/6 | — | MLP0+MLP1 pair (99.2% jointly) |
| 2 reverse | 5/13 | — | likely MLP1/MLP2 (excluded paths 57%, 17%); group check running |
| 7 histogram | 6/29 | 7 paths through L1H1, L1H3 (reading MLP0) | — |
| pa (planted) | 5/11 | the planted position route (L0H1 paths) | expected |
| pc (planted) | 10/10 | 1 (L0H0 → MLP0) | — |

Overall: the decompiler's programs contain many paths with no single-swap effect (often over half), and in 4/9 models
miss relevant paths. Natural backup groups were found in 2 models; reverse is pending.

## E016 — Robustness beyond single swaps (planned 2026-11-30, before running)
Programs: original decompiler (level B v1 programs and head sets), our single-swap head sets (E010), closure head sets
(E011). Models: InterpBench set (24, 13, 14, 7, 19n, 103, 2, pa, pc).
- **A. Multi-swap.**
  - Exact: all pairs of heads (+ MLPs), and triples where cheap.
  - Random: intervention sets of size k drawn uniformly (k ~ Uniform{1..all}), donors random; N = 2,000 sets per model.
    Report the agreement rate with a 99% Clopper-Pearson lower bound, and agreement as a function of k.
- **B. Position-specific swaps:** swap a component at one position only (each position in turn, sampled donors).
- **C. Right answer for the right reason:** under each single swap, compare each program variable with the network
  component it is aligned to (same categorical value, or the same argmax of its read-out), not only final answers.
- **D. Per-class worst cases:** agreement restricted to input classes (e.g. decision positions, lengths, membership).

Order: A first (core twin claim), then B, D, C.
**E016 addition — E. Value interventions (Nathan, 2026-11-30).** For each program line (aggregate variable or MLP-table
output), set its variable to each legal value of its type, including values no real input produces in that context, at
all positions and at single positions. Network counterpart: the line's aligned path gets the contribution that value
produces along the path. Path maps are linear in one-hot values, so this is exact (cf. E013 Net.comp). Compare answers.
Stronger than real-value swaps; tests the code's semantics (e.g. first occurrence: set a1 = c where the token is b →
the program pushes c; does the network?).
**Scope (decided with Nathan).** Activations the program cannot express (steering vectors, random or scaled
activations) are out of scope and stated as such; no projection test.
**E016 implementation (2026-12-01).** `scripts/e016_robustness.py`, parts A, B and D on the head-level programs of
E011 (original / single-swap / closure); heads outside a program are replaced by their mean output.
- A(i): all head pairs × 2 donor orders.
- A(ii): 400 random head sets (k ~ U{1..all}), one donor order each. Reported: mean, 1st percentile, share of sets
  ≥ 0.9 with a 99% Clopper-Pearson lower bound, agreement by k.
- B: one program head swapped at one position.
- D: single-swap agreement per output position (worst reported).

Parts C (internal agreement) and E (value interventions) follow on the readable programs (level B v2).
Output: `runs/E016/robust_<model>.json`.
**E016-E first result (2026-12-01), case 24** (`scripts/e016_values.py`; diagnostic `runs/E016/values_24.json`).
The value-intervention machinery is validated: setting `a1` (L0H0's token aggregate) to a at every position → network
and program both output a everywhere; to c → both output c everywhere.
**Setting a1 = b at every position: the network outputs a everywhere, the program b (agreement 0.0).** Over all
values × {all positions, 3 single positions}: mean 0.77, worst 0.0.

On real inputs a1 always equals the current token (the head finds earlier copies of it), so no real-value swap can
create "a1 = b where the token is not b". The network does not simply copy a1 in that unrealisable context. It combines
it with other information, consistent with the MLP0 route the program lacks (E014: lm_head ← mlp-0, 98.5%).
⇒ Value interventions expose a semantic gap that single swaps, multi-swaps and line-level swaps all missed.

**E016-C: not yet reliable.** The argmax decoder (nearest legal value to the network's path vector) gives 0.40, but the
network's head output is a mixture (partly start-token / sink attention). To fix: compare the program's distribution
with the network vector's least-squares decomposition over legal value vectors.
**E016-C fixed (2026-12-01).** Two bugs:
- when the swapped head is the line's own head, the network side read the base input's path instead of the donor's;
- for downstream lines, the program side reused its unswapped value.

Fixed: donor path on the network side; the program's value captured under the swap (`S.capture` hook in
`e013_levelB_v2._gp`). The comparison is now a distribution comparison (non-negative least-squares mix of legal value
vectors vs the program's distribution) plus argmax agreement.

Case 24: argmax agreement 1.000, total variation 0.0001. The line tracks the network internally under swaps. The 0.40
reported above was the bug. The only gap on case 24 is the value-intervention one (a1 = b).

## E016-A2 — Multi-interventions at the PROGRAM level (planned 2026-12-01, before running)
**Rationale (Nathan).** A program makes claims about its own variables. The meaningful twin test is therefore any
combination of interventions on program variables, with the network counterpart swapping the aligned components
together. Random sets of arbitrary heads (A) create internal states no program variable describes, and only a program
equal to the network can predict them. A stays as a diagnostic; A2 is the requirement. Backup groups are not merged into
single variables for now.
**Head level.** Variables = program heads.
- All pairs of program heads (2 donor orders).
- 400 random subsets of program heads (k ~ U{1..|program|}), one donor order each.
- The same heads are swapped in the network; heads outside the program are untouched in both.
- Reported: mean, 1st percentile, share of sets ≥ 0.9 with a 99% Clopper-Pearson lower bound, by k.

**Line level** (readable programs, next): variables = code lines; joint swaps of lines vs joint swaps of their aligned
network paths.

## E016-F — Function-swap (code-edit) interventions (planned 2026-12-01, before running)
Readable programs (level B v2): 24, reverse (2, P4b code), trend (13, P4b code). For an attention line: replace its
primitive in the program; in the network, impose the edited program's attention pattern for that head (dummy position
dropped, rows renormalised), everything else real. Compare answers (same at every position). Also report the network
change vs unedited (how disruptive the edit is) and the unedited agreement.

Edits:
- 24: L0H0 k==q → k!=q.
- 2: L3H0 mirror_10 → mirror_9 / mirror_11 / posfactor offset_1 / posfactor diag.
- 13: L0H1 k==q+1 → k==q+2 / k==q-1 / k==q; L0H0 numeric ⓐ → k==q-1 (also tests naming ⓐ).

Output-line edits (e.g. copy → succ) are to follow.
**E016-F results (2026-12-01)** — `runs/E016/function_swap.json`; 3,000 inputs per model. Columns: whole-sequence
agreement; per-position agreement; per-position excluding answer positions where the edited head points at the start
token; network answers changed by the edit.

| model: edit | sequence | per position | per position, excl. BOS target | network changed |
|---|---|---|---|---|
| trend: next → next-but-one | 0.909 | 0.989 | 0.997 | 0.96 |
| trend: next → previous | 0.972 | 0.997 | 1.000 | 0.99 |
| trend: next → self | 0.994 | 0.999 | 0.999 | 0.99 |
| trend: numeric ⓐ → previous (hard / soft ×10) | 0.85 / 0.87 | 0.983 / 0.986 | 0.995 / 0.998 | 0.24 |
| reverse: mirror 10 → 9 | 0.000 | 0.832 | 0.936 | 1.00 |
| reverse: mirror 10 → 11 | 0.163 | 0.864 | 0.939 | 1.00 |
| reverse: mirror → previous position | 0.000 | 0.820 | 0.923 | 1.00 |
| reverse: mirror → self | 0.834 | 0.980 | 0.980 | 1.00 |
| first occurrence: k==q → k!=q | 0.245 | 0.769 | n/a* | 1.00 |

\* The BOS-target detector uses argmax and fails for uniform patterns.

**Conclusion.**
- Trend is editable like code: edits that change 96-99% of answers are predicted at 99.5-100% per position.
- Reverse is editable at most positions (92-98%). Failures concentrate where the edit makes the head read the start
  token: there is no token there, and program and network then output different arbitrary tokens (the sink / BOS
  semantics are undefined in the program). The whole-sequence metric (0%) mostly reflects that one position.
- First occurrence is less editable (77% per position), consistent with the value-intervention gap (E016-E: the network
  does not just copy the head's value).
- Naming trend's ⓐ "previous" is faithful per position (99.5%) but loses 13-15% of whole sequences.

**Implications.**
- Define what reading the start token means: an explicit sink / default value, cf. `.or_sink()`.
- Report per-position agreement alongside whole-sequence agreement.
**E016-G case 24 (2026-12-01)** (`runs/E016/delete_24.json`).
- Deleting the output line (project a1): network changes 99.97%; the program predicts it at 1.000 per position.
- Deleting the aggregate line a1 (average value): 0.33 per position. The network's L0H0 output also feeds MLP0, a route
  the program lacks (E014: lm_head ← mlp-0, 98.5%), so averaging a1 is not equivalent.

Same gap as the E016-E value intervention. A path-aware program including MLP0 should fix both. Running 13 / 2 (P4b),
14, 19n.
**E016-G results (2026-12-01), all deletion runs** (`runs/E016/delete_*.json`; per-position agreement).

**Output-term deletions.**
- 24: 1.00. 19n: 0.998-0.999. 14: 0.999 / 1.000 / **0.52** (mlp-1). 13: 0.96.
- 2 (P4b): 1.00 / **0.04** (attn_output-3-0-mlp-1) / 0.95.

**Intermediate deletions (average value).**
- 13 aggregates 0.92-0.94; 13 mlp-0 **0.43** (program 0% change vs network 99.6%).
- 2 mlp-0 / mlp-1 / attn_output-3-0-mlp-1 **0.046** (program 100% change, network 0%: wrong carrier).
- 19n L1H1 line 0.88 (program 88%, network 0%: hidden backup); 19n L0H0 aggregate 0.72.
- 14 0.91-0.99. 24 a1 0.33 (missing MLP0 route).

**Pattern.** Every deletion failure falls on a known structural problem (wrong carrier, hidden backup, missing route),
i.e. the targets of the v1 construction.

**Deletion vs swap.** Verified on 19n: removing MLP0's direct term changes 0% of answers, swapping it changes 81%. The
term agrees with the other routes, so removing it leaves the answer intact while a swap injects conflicting evidence.
Deletion is the weaker test under redundancy or agreement between routes; both are kept in the battery.

## E017 — First intervention tests on a conventionally trained model: the paper's Tomita 7 (planned 2026-12-01)
Program (E007 `exp019`, 2 edges): L0H0 (qk token × token, v token) → L1H0 (qk and v = L0H0's output) → output;
no MLPs; all LayerNorms linear (paper setting). Language 0*1*0*1*; lengths 1-50; offsets 0..(150 − len).
1. **G1 exhaustive** (`enumerate_check.py`): every string × offset (~3e7 inputs).
2. **Interventions** on a sample. Strings of each length grouped at a common random offset; donors are drawn from the
   same (length, offset) group. BCE match rule (sign of every logit at every non-EOS/PAD position). Tests:
   - single swaps of L0H0, L1H0, MLP0, MLP1 (MLPs are outside the program: the program predicts no change);
   - both heads swapped together (all program-level combinations);
   - deletion of each head (set to its group average).
3. **Not this pass:** value interventions. With real LayerNorm and position embeddings in the value input, the network
   counterpart of "token c" is not exact.
**E017 v2 (planned 2026-12-01)** (`scripts/e017_bce_battery2.py`, chained after v1).
- Exhaustive over all 15 subsets of the 4 components (2 heads, 2 MLPs), both swap and delete (group mean); inputs are
  sampled, so each result gets a 99% Clopper-Pearson lower bound.
- Per-position single-head swaps.
- Single-head swap agreement by string length.

Next pass: value interventions / internal agreement (network LayerNorm scale read at the position), function swaps
(after post-processing to primitives), approximate path relevance.
**E017 v1 results (2026-12-01)** — `runs/E017/battery_bce_tomita7.json`; 17,120 inputs, 100 (length, offset) groups.
Clean agreement 1.000 (sampled).

| intervention | network changed | agreement |
|---|---|---|
| swap L0H0 | 0.82 | **0.74** |
| swap L1H0 | 0.63 | **0.56** |
| swap both heads | 0.91 | **1.00** |
| swap MLP0 / MLP1 | 0.0002 / 0 | 1.00 |
| delete L0H0 / L1H0 / both | 0.42 / 0.61 / 0.69 | **0.47 / 0.09 / 0.09** |

**Conclusion.** The first conventionally trained model is much less clean than InterpBench (single swaps ~0.99
there). The program is exact on consistent states (clean; both heads swapped together ≈ the donor's computation) but
mispredicts mixed or averaged states.

Hypotheses:
- (i) constant (linear) LayerNorm scales, which cannot follow the real scale in mixed states (cf. aaaastar);
- (ii) missing direct routes into L1H0: the network's L1H0 reads token / position embeddings directly, the program only
  L0H0's output. These agree in consistent states and conflict in mixed ones.

Tests: frozen-network LN on the program side (diagnostic); add the direct embedding paths into L1H0. Good early v1 case.
**E017 diagnostics (2026-12-01)** — `runs/E017/diag_bce_tomita7.json`. Two diagnostics:
- (i) the program with the network's real LayerNorm scales under the same intervention (frozen; diagnostic only);
- (ii) a restricted network whose L1 attention input = L0's attention output + the clean mean of everything else
  (the program's route into L1H0, with exact weights and LayerNorm).

| intervention | network changed | (i) program, real LN | (ii) restricted network |
|---|---|---|---|
| swap L0H0 | 0.81 | 0.742 | **0.742** |
| swap L1H0 | 0.62 | 0.553 | **1.000** |
| swap both | 0.91 | 0.9995 | 1.000 |
| delete L0H0 | 0.42 | 0.407 | 0.459 |
| delete L1H0 | 0.61 | 0.237 | **1.000** |

**Conclusion.** LayerNorm linearisation is not the cause: real scales change nothing. The cause is missing routes.
- The L0H0 failures come from routes into L1H0: in the network, L1H0 also reads token / position directly, and the
  restricted network reproduces the program's failure exactly.
- The L1H0 failures come from routes into the output: the program's lm_head reads only the L1H0 path, while the
  network's output also reads the embeddings / L0H0 / MLP routes.

These routes agree with the main route on every real input, so sufficiency pruning drops them; they matter only in mixed
states. This is the same phenomenon as backups and first occurrence's MLP0 route, now in a conventionally trained model.
⇒ A path-aware v1 case: those routes should show nonzero swap relevance and be included.
**E017 v2 results (2026-12-01)** — `runs/E017/battery2_bce_tomita7.json`; all 30 subsets of {L0H0, L1H0, MLP0, MLP1} ×
{swap, delete}; 99% Clopper-Pearson lower bounds.
- **Consistent combinations pass:** both heads swapped (± MLPs) 1.000 (lower bound 1.000).
- **Deletions involving L1H0** 0.04-0.12 (missing output routes).
- **New natural backup pair:** MLP0 / MLP1 each 0% network change alone, jointly 7.1%. The program has neither MLP:
  0.929.
- **Swapping MLPs along with L0H0 restores agreement:** L0H0 alone 0.742 → + MLP0 0.916 → + both MLPs 0.975. The MLPs
  carry the direct route that conflicts in L0H0-only swaps.
- **Per-position single-head swaps:** L0H0 0.937, L1H0 0.931 (vs 0.74 / 0.56 whole-sequence).
- **By string length** (single-head swaps): 1-2 → 1.00; 3-4 → 0.92-0.97; 5 → 0.76; 10 → 0.71; 20 → 0.64; 50 → 0.59.

Consistent with the diagnosis: exact on consistent states; failures exactly where pruned agreeing routes and the MLP
backup pair conflict. Fix = path-aware construction. Tomita 7 is a v1 known-answer case.
**E016-A2 result for 19n (2026-12-01) — prediction falsified.** Program-level combinations (random subsets of the
program's OWN heads; heads outside untouched in both).

| program | heads | k = 1 | 2 | 3 | 4 | 5 | 6 | 7 | sets ≥ 0.9 (99% lower bound) |
|---|---|---|---|---|---|---|---|---|---|
| original | 2 | 0.23 | 0.06 | | | | | | 0.00 |
| single-swap | 1 | 0.02 | | | | | | | 0.00 |
| closure | 7 | 1.00 | 0.94 | 0.74 | 0.53 | 0.50 | 0.59 | 0.79 | **0.22** |

The expectation was that the closure program would pass program-level combinations. It does not. The one excluded head
(L1H3, constant on real inputs, replaced by its mean) responds to mixed states created by 3-5 simultaneous swaps of
program heads, even though it is never intervened on. So program-level robustness to combinations of any size requires
all 8 heads (the whole network) for 19n.

Lesson for v1: replacing dropped parts with their mean is the brittle element. Dropped parts need response-aware
stand-ins ("inert unless …", guarded constants) or must be included.

Open goal choice (for Nathan): require exact program-level robustness up to pairs (closure: 0.94) and report larger
combinations with bounds, versus requiring any size.

## V1 — Path-aware decompiler v1, first runs (2026-12-01)
`src/ibdecomp/construct.py`, `scripts/decompile_v1.py`. Pipeline so far: S1 relevance (+ backup groups) → S2
stage-2 config (closed) → injection → decompiler stage 3 with sparsity coefficient 0 (constants only) → quick check.

**Case 24.**
- Structure from relevance: L0H0 (q, k, v ← wte), MLP0 ← L0H0's token aggregate, lm_head ← {L0H0 aggregate, MLP0}.
  6 paths; no backups. **Includes the MLP0 route the original program lacked.**
- Stage-3 fit kept everything: acc_match 1.0.
- Quick check: clean 1.000; every single-head swap 1.000. About 4.5 min end to end.

**Post-processing (naming), done with the original matcher's clean-accuracy acceptance.** MLP0 → keep_one(a1)
(identity); direct a1 → output term → zero; MLP0 → output → copy (diag). Readable code:
`s1 = select(token, token, k==q)`; `a1 = aggregate(s1, token)`; `project(a1, inp==out)`.

The renamings keep clean accuracy because a1, MLP0 and the token agree on real inputs. Whether they survive
interventions is being tested (E016-E/G on `runs/V1/24/fit`).

**Infrastructure fixes.**
- `run_convert_mlp.py` hard-codes `../../../share/saved_models`: our converted models are now symlinked into the
  worktrees' `share/saved_models`.
- `e012_levelB.load_program` accepts `PROGRAM_DIR`.
**V1 case 24, line-level tests on the named v1 program (2026-12-01).** `PROGRAM_DIR=runs/V1/24/fit`; E016-E / C / G.
- Value interventions: mean 0.77, worst 0.00 (a1 = b), unchanged from the original program.
- Internal agreement: 1.000.
- Deletions:
  - output a1 term **0.34** (was 1.00 in the original);
  - output MLP0 term 0.67;
  - line a1 0.33;
  - line MLP0 0.20.

**Interpretation.**
1. Naming with clean-accuracy acceptance degraded faithfulness: it zeroed the direct a1 → output term and made MLP0 an
   identity pass-through. Deleting the "zero" term changes nothing in the program but 99.97% of the network's answers.
   ⇒ S4 acceptance by line-level tests is necessary (design §3). It is the next build item.
2. Including MLP0 did not fix a1 = b. Value interventions create unrealisable states (a1 ≠ token) in which a route that
   is irrelevant on realisable states takes over (cf. 19n dormant L1H3 under combinations). Relevance on realisable
   states cannot see it.
   ⇒ The S3 repair loop (counterexample-guided route search) is needed. Test case: 24's a1 = b.
**V1 S4 naming acceptance, case 24 (2026-12-01)** — `scripts/name_accept.py`; `runs/V1/24/fit/name_accept.json`.
Suite: per-position agreement with the network.

| test | unnamed | named | accepted |
|---|---|---|---|
| clean / swap L0H0 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| delete output a1 term | 0.34 | 0.34 | 0.34 |
| delete output MLP0 term | 0.67 | 0.67 | 0.67 |
| delete line a1 | 0.98 | 0.33 | **0.98** |
| delete line MLP0 | 0.33 | 0.20 | 0.005 |

Reverted: MLP0 conversion (keep_one) and the lm_head MLP0 primitive.

- Acceptance fixed the naming regression on "delete a1".
- Flaw: a revert is kept whenever the worst gap shrinks, even if another test worsens (MLP0 line 0.20 → 0.005). Fix:
  no test may get worse.

**Structural finding.** The unnamed v1 program fails the output-term and MLP0 deletions. In the network, removing the
direct a1 term changes 99.97% of answers; in the program, the MLP0 route compensates. The program's MLP0 (inputs:
a1 + fitted constants) is not the network's MLP0 once parts are removed. MLP0 likely needs inputs that relevance did
not flag (e.g. the token directly), which matter only jointly or in unrealisable states (same family as a1 = b).
⇒ The S3 repair loop is the core of the method. Case 24 targets: the deletions and a1 = b.
**V1 S3 repair loop, case 24 (2026-12-01)** — `scripts/repair_v1.py` (restricted-network surrogate; candidates: single
excluded leaf paths into program consumers, and whole-head bundles). Both runs stopped with no improving candidate.

**Diagnosis of a1 = b** (`scripts/v1_diag_a1b.py`): under a1 = b the network answers "a" at every position (even
token c). The inert head **L1H2** wakes up and dominates (+21,024 to the answer-vs-b margin); L0H0, MLP0, L1H1, L1H0
and L1H3 all push toward b.

**Direct bundle checks** (restricted network):

| structure | paths | a1 = b | other notes |
|---|---|---|---|
| v1 | 6 | 0.00 | — |
| + L1H2 bundle | 57 | 0.00 | some tests worse, e.g. delete a1 0.11 |
| + all L1 heads | 189 | **≥ 0.99** | deletions 0.84-0.99; a1 = BOS 0.50, a1 = PAD 0.86 |

⇒ The wake-up needs all four (inert-on-real-data) L1 heads jointly. Greedy single additions cannot find it, and the
program grows about 30× for one intervention in a state no real input produces.

**Proposal (for Nathan):** make the value range a setting, analogous to k_max. Required: values the line takes at that
position on some real input ("realisable in context", ordinary tokens). Reported: all legal values. The remaining
real-input issue for case 24 is deletions (averages), the same mean-replacement issue as 19n.

## V1-IIT — Intervention-aware fitting of program parameters, case 24 (planned 2026-12-01, before running)
Idea: instead of fitting the program's free parameters (stand-in constants for dropped inputs, query biases) on clean
inputs only, fit them so that the program under an intervention matches the network under the same intervention
(the reverse of interchange intervention training: the network is fixed, the program's parameters are trained).
Program: the v1 case-24 fitted program (`runs/V1/24/fit`, 6 paths). Free parameters: `oa_vecs.output_vertex_oa`
(lm_head and MLP0 stand-ins) and `q_bias_term`.
Loss: KL(program ‖ network) on the answer positions, summed over:
- clean inputs;
- swaps of L0H0;
- deletions (average value) of the a1 line and the MLP0 line.

Held out (never trained on): deletion of each output term; value interventions a1 = c for every c.
Report the test suite before and after (per-position agreement with the network).
Expectation: deletions improve; a1 = b does not (it needs the dormant heads' behaviour, not a constant).

### V1-IIT results (2026-12-01) — `scripts/v1_interv_fit.py 24`, `runs/V1/24/interv_fit.{json,out}`
Adam, lr 0.01, 300 steps, batch 256; 92 s. Summed KL fell from 79.8 to 75.3. **The agreement suite did not change on any test**
(before = after, per-position agreement, 3000 inputs):

| test | agreement | program answers (class counts) | network answers |
|---|---|---|---|
| clean / swap L0H0 | 1.00 / 1.00 | — | — |
| delete line a1 (train) | 0.98 | all 0 | almost all 0 |
| delete line MLP0 (train) | **0.33** | 1 or 2, never 0 | 0 or 2, never 1 |
| delete output a1 (held out) | **0.33** | unchanged (= clean) | all 0 |
| delete output MLP0 (held out) | **0.67** | unchanged (= clean) | 0 or 2 |
| value a1 = 0 / 1 / 3 (held out) | 0.22 / 0.02 / 0.00 | all 1 | mostly 0 |
| value a1 = 2 / 4 | 1.00 / 1.00 | | |

Per-test KL (DIAG=1): clean 0.08; delete MLP0 68.6; delete output a1 68.2; delete output MLP0 40.5; value a1=3 261.

**Reading.**
- The free parameters are constants: stand-ins and query biases. A constant shifts every input the same way, so it
  cannot fix a disagreement whose sign depends on the input.
- **The failures are in the shape of the program's two output terms (the direct a1 term and MLP0).** In the program,
  each term alone gives the full clean answer: deleting either one leaves every answer unchanged. In the network, the
  answer needs both, plus input-dependent contributions from paths the program replaced with constants. Removing the
  direct term sends the network to class 0. The program is *more redundant* than the network: its terms have larger
  margins than the network's.
- Under the value a1 = c (unrealisable) states, the program's MLP0 extrapolates to class 1, while the network's goes
  to class 0.
- Prediction held for a1 = b. Prediction failed for deletions: they did not improve either.

**Consequence for the decompiler.** Intervention-aware fitting must act on the line functions themselves, not only on
constants. Candidates:
- (a) refit the MLP0 line's function (its table or converted MLP) under the intervention loss;
- (b) let a fitted per-term scale multiply each output term, so the program's margins match the network's:
  one readable number per line;
- (c) accept that these deletions probe states the program's structure does not model, and report them (the
  "realisable in context" definition).

(b) is the cheapest next prototype.

### V1-IIT step 2: per-output-term scales (2026-12-01)
**Added:** one positive scale per output term (a1 direct, MLP0), trained with the stand-ins. The loss is now
cross-entropy on the network's answers, each test weighted equally.

**SGD runs:** Adam, lr 0.03, 300 steps.
- A: trained on the train tests. B: trained on the train tests plus the output-term deletions.
- **Neither changed a single deletion answer.** Both scales shrank to about 0.1, which made the program less confident
  everywhere: cross-entropy fell, the answers did not move. A degenerate solution. The only gain was value a1 = 1
  (0.02 → 0.12 in A, 0.86 in B).
- Files: `runs/V1/24/interv_fit_scales{A,B}.{json,out}`.

**Exact check (LP=1):** with the stand-ins fixed, program logits under every test are exactly linear in the two scales
plus a logit-space constant shift dc (checked: error ≤ 2e-5). So "does any setting work" is a linear program: minimise
summed hinge slack (margin 0.1) with HiGHS, 300 inputs. File: `runs/V1/24/interv_fit_lp.json`.

| fit on → | identity | train tests | all but value settings | all tests |
|---|---|---|---|---|
| (s_a1, s_MLP0) | (1, 1) | (0.026, 0.158) | (0.019, 0.018) | (0.012, 0) |
| clean / swap L0H0 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.68 / 0.68 |
| delete line a1 | 0.87 | 0.99 | 0.99 | 0.99 |
| delete line MLP0 | 0.33 | **0.84** | **0.81** | 0.81 |
| delete output a1 | 0.34 | 0.34 (held out) | **1.00** | 1.00 |
| delete output MLP0 | 0.68 | **1.00 (held out)** | **1.00** | 1.00 |
| value a1 = 0 / 1 / 3 | 0.22 / 0.02 / 0.00 | 0.50 / 0.86 / 0.00 | 0.50 / 0.86 / 0.00 | 0.50 / 0.86 / 1.00 |

**Reading.**
- **A setting that fixes the output-term deletions exists.** The SGD failure was the optimiser and the loss, not the
  parameter family.
- In that setting, both terms shrink about 50× relative to the constant. The program's terms were far more decisive
  than the network's, and at the right size the program reproduces the network's deletion behaviour.
- Generalisation is partial:
  - the train-only fit gets the held-out "delete output MLP0" right (1.00);
  - it does not get "delete output a1" (0.34). That deletion has to be in the fitting set.
- Delete line MLP0 tops out at about 0.81–0.84, below the tolerance. Scales and a constant cannot reach it: it needs
  MLP0's function itself, or the paths the program dropped.
- Value settings a1 = 0 / 3 (states no real input produces) stay unreachable without sacrificing clean accuracy:
  fitting on all tests drops clean to 0.68. This supports the "realisable in context" definition.

**For the decompiler.** Fit the output combination (per-term weights plus output constant) with this exact LP over the
realisable intervention suite, not with SGD. It is cheap and exact for this layer. The weights print as one number
per line.

### V1-IIT step 3: refitting MLP0 (2026-12-01)
Following Q35: fit on every swap and deletion test; certify on 3000 inputs never used for fitting (`FIT_IDX` /
`EVAL_IDX`). Value settings are reported only.

**Gradient descent.** Adam, multiclass hinge loss (margin 0.5), 600 steps, each test weighted equally.

| run | trainable | delete output a1 | delete output MLP0 | delete line MLP0 | note |
|---|---|---|---|---|---|
| H0 | scales, constants, q bias | 0.33 | 0.67 | 0.35 | |
| H1 | + MLP0's weights (11.7k) | 1.00 | 0.33 | 0.48 | weights moved 40% |

Clean and swap stay at 1.00 in both. Gradient descent does not reach what the exact solve found for H0's parameter
family; with MLP0 trainable, one test is traded for another. Files: `runs/V1/24/interv_fit_H{0,1}.{json,out}`.

**Exact check (LP=1 LP2=1).** a1 takes only **12 distinct values**, and MLP0 reads only a1. So MLP0 can be any table
from a1 values to output-logit vectors, plus one free entry per position for the off-grid input "mean a1". All tests are
then linear in (scale, constant, table) → LP. 150 inputs, in-sample, all six realisable tests fitted together; 300
inputs hit a HiGHS numerical failure. File: `runs/V1/24/interv_fit_lp2.json`.
- Best free table: clean 1.00, swap 1.00, delete line a1 0.98, delete output a1 1.00, delete output MLP0 1.00,
  **delete line MLP0 0.83**.
- **No MLP0 function reaches the tolerance on deleting the MLP0 line.**
- Ceiling: under that deletion the program's answer can depend on the input only through (a1 value, position). The
  network's answer is not determined by them: the majority answer within each (a1, position) group agrees only
  **0.895** of the time. Adding the current token raises this to 0.91; the previous token to 0.905.
- So when MLP0 is mean-ablated, the network reads information that no line of this program carries (some of it
  token-level). That is a missing path, not a wrong function.
- Note: mean-ablating MLP0 is itself a state no real input produces: an average output.

**Conclusions for the decompiler.**
1. Refitting a line's function cannot repair a test whose answer depends on information outside the program's lines.
   The LP / ceiling check tells the two cases apart cheaply:
   - ceiling < tolerance → structure is missing (S3 repair, or report);
   - ceiling ≥ tolerance but fit < tolerance → refit functions (S5).
2. When everything downstream of the refitted line is linear, use exact LPs, not SGD. SGD trades tests against each
   other and finds degenerate solutions.
3. Case 24 status: with fitted output weights, every swap and deletion test passes except "delete line MLP0" (0.83 at
   best). That one is a mean-ablation state, so it falls under the pending "realisable in context" decision.

### V1-IIT step 4: attention scores and intermediate line weights (2026-12-01)
Same setup as H0 (hinge 0.5, fitted on all realisable tests, certified on held-out inputs, 600 steps). Added:
- **A:** L0H0's query and key weights (its token × token score table), lr 1e-3, gradients masked to that head.
- **I:** one weight on a1 as MLP0 reads it.
- **AI:** both.

Files: `runs/V1/24/interv_fit_{A,I,AI}.{json,out}`; the score tables before and after are in the json.

| run | delete line MLP0 | delete output a1 | delete output MLP0 | loss at 550 | note |
|---|---|---|---|---|---|
| H0 | 0.354 | 0.333 | 0.666 | 0.5497 | baseline |
| A | 0.367 | 0.333 | 0.666 | 0.5496 | score table moved 133%; loss identical |
| I | 0.333 | 0.333 | 0.666 | 0.5241 | a1 → MLP0 weight 0.21 |
| AI | 0.333 | 0.333 | 0.666 | 0.5241 | identical to I; scores moved 202% |

Clean and swap stay at 1.00 in all runs.

**Why neither helps.**
- **Attention is saturated.** L0H0's scores are in the thousands, so softmax is a hard select and its gradient is ~0.
  - Adam normalises gradient size, so the weights still moved about lr per step: large drift in the score table, no
    change in which key wins, the same loss to 4 decimals.
  - Lesson: report *behavioural* drift (has the attention pattern or argmax changed?), not weight drift. Add an L2
    pull toward the initial weights.
  - Which key wins is a discrete choice, out of gradient descent's reach.
  - Softening the attention instead would make the program attend differently from the network on clean inputs.
- **The intermediate weight was already covered.** The step-3 free-table LP allowed *any* function of a1 for MLP0,
  which includes "MLP0 of a scaled a1". So I could not beat that LP's 0.83 bound. I should have predicted this before
  running.

**Status for case 24.** Every trainable lever has been tried or shown unnecessary:
- output weights and constants: exact LP;
- MLP function: free-table LP bound;
- intermediate weights: implied by that bound;
- attention: saturated, discrete.

The remaining failure, "delete line MLP0" (mean-ablation), is informational: it needs a new path, or the
"realisable in context" scope decision.

## V1b — Decompiler v1 with intervention-aware output fit and ceiling diagnosis (planned 2026-12-01, before running)
**Pipeline** (`scripts/decompile_v1b.py`):
1. S1 relevance → S2 structure → stage-3 fit (`decompile_v1.py`).
2. S3' (`v1_interv_fit.py`, LPG mode): an exact LP fits per-output-term weights and a logit-space constant on 200
   FIT inputs, over every test except value settings:
   - clean;
   - single swaps of each program head;
   - average-value deletion of each line;
   - deletion of each output term.
3. Certify on 1000 held-out inputs.
4. For each failing test, the ceiling: the best any readout of the program's output-term values (plus position) could
   do. Below tolerance → missing information; otherwise → refittable.

**Engineering change:** MLP-line deletion now patches the MLP's value for every consumer, not only the unembedding.

**Models:**
| model | known answer |
|---|---|
| 24 | missing information on "delete line MLP0" (0.82 held out, ceiling 0.88) |
| 14 | leak |
| 19n | hidden backup L1H0/L1H2 |
| 103, 2 | wrong carrier (lines tied to MLP copies) |

Not yet: Tomita 7 (binary-output harness).

**Predictions:**
- 14 and 103: output-term deletions improve, as in 24.
- 19n: deleting a backup member stays a missing-information failure (the backup is outside the structure), unless
  relevance already includes both members.
- 2 and 103: carrier errors show up under swaps; the ceiling should call them missing information.

**V1b first attempt (2026-12-01): pipeline bug, not a result.** Stage 3 failed on 14 (acc_match 0.028, KL about 11,
"loss stuck") and on 103 ("total product count 0, nothing to prune" → placeholder metrics 0 / 0).
- Cause: S2's closure added heads through their value paths only, leaving q / k EMPTY (uniform or token-only
  attention). Position-only q / k paths were dropped because swaps cannot test them; E014 had already flagged them
  as untested, not irrelevant.
- Case 24 survived only because its one head attends by token.
- Fix (`construct._close`): every program head gets its single-swap-relevant q / k sources, and always `wpe`.
- Rerun of all five from scratch; the old case-24 run is kept in `runs/V1/24_pre_qkfix`.

**V1b rerun, model 14 (2026-12-01): second structural gap.** Even with the q / k fix, stage 3 fails on 14
(acc_match 0.028, KL starts at 11.8).

Restricted-network check of 14's structure (43 paths):

| stand-ins for everything outside the structure | agreement with the network |
|---|---|
| per-position clean means | 0.84 |
| one global mean (what the decompiler's OA vectors are) | **0.42** |

- The original decompiler's program for 14 uses L1H3 (reading MLP0) and MLP1. Ours has neither: swap relevance calls
  them irrelevant.
- Their contribution is mostly position information, which swaps cannot change (donor and base share positions), but
  which a single constant destroys.
- **Fix to make (D14 amendment):** a node or path is relevant if swapping it OR replacing it with the program's stand-in
  (a position-independent constant) changes the answer. The relevance test must use the program's own
  ablation, not only swaps.

Case 24 (rerun): size 8 (6 + 2 wpe q / k paths); results unchanged (5/6 fitted tests pass; MLP0-line deletion 0.82,
ceiling 0.88).

**V1b changes, before rerunning all five (2026-12-01).**
1. **Relevance gets a constant test (D14 amendment)** (`PathRelevance(const_test=True)`, the default). A path or node
   is relevant if swapping it OR replacing it with its mean over inputs and positions changes the answer on more than
   δ of the inputs. Swaps cannot see information carried by position; the decompiler's constant stand-ins destroy it.
2. **Pre-check gate before stage 3:** the structure on the exact network with position-independent stand-ins
   (`Restricted(global_means=True)`). Takes seconds. If agreement is below `V1_GATE` (0.9), stage 3 is skipped and
   reported.
3. **Smaller stage 3:** pretraining 500 → 200 steps; testing 24,000 → 3,000 samples (env `IB_PRETRAIN_STEPS`,
   `IB_TEST_STEPS`; the decompiler's defaults are unchanged).
4. **Threads:** two chains at 4 threads each on 8 cores. Previously three at 4, load average 10–17.

The swap-only case-24 run is kept as `runs/V1/24_v1b_swaponly`.

**Prediction:** 14 passes the pre-check and picks up L1H3 and MLP1, or their position-carrying parts. Structures grow
by their position paths.

**V1b third fix: analytic stand-ins (2026-12-01).**
- **Cause:** model 14 still failed (acc_match 0.027, KL 15.9) although the pre-check gave 0.9997.
  - The program's L1H2 attention differed from the network's by up to 0.97.
  - Our injection started every stand-in at **zero**, including the query biases. The decompiler's stages 1–2
    normally train them before stage 3, and stage 3 alone cannot recover.
- **Fix:** `construct.standin_init` runs the full converted model once, in its own residual space with LayerNorm
  linearised as a zero-mean projection, and sets:
  - each MLP / output stand-in = mean over inputs and positions of (consumer input − its config paths);
  - each query bias = (mean of layer input − the head's q paths) @ W_Q[h].
  The query biases are loaded into stage 3 by a small hook (`IB_QBIAS_INIT`, decompiler branch).
  The redundant quick check is now opt-in (`V1_QUICK=1`).
- **Result on 14:** stage-3 KL starts at 0.001; final acc_match **1.000**, KL 0.00015. Whole S1 → stage 3 takes
  **55 s** wall, versus 20+ minutes and a failure before.

### V1b results, five models (2026-12-01)
Constant test, closure fix, analytic stand-ins and the two-pass S3' are all in.

| model | size | pre-check (global constants) | stage 3 | S3' fitted tests passing | relevance time |
|---|---|---|---|---|---|
| 24 | 8 | 1.000 | acc 1.000 | 5/6 (MLP0-line deletion 0.82, ceiling 0.88) | 2–4 min |
| 14 | 44 | 0.9997 | acc 1.000, KL 0.00015 | **38/38** | 50 s |
| 2 | 14 | 0.29 | skipped | — | 56 min |
| 103 | 14 | 0.48 | skipped | — | 25 min |
| 19n | 15 | 0.77 | skipped | — | 12 min |

**Model 14:** all 38 swap / deletion tests pass, single head swaps, every line and every output term included.
The only failures are value settings on L0H0's line (0.00), where groups are too small for a ceiling. S3' takes
about 1 min with the two-pass decomposition.

**2, 103, 19n:** the structure is insufficient. Restricted network with per-position means instead of global
constants:

| model | per-position means | global constants |
|---|---|---|
| 2 | 0.89 | 0.29 |
| 103 | 0.60 | 0.48 |
| 19n | 0.60 | 0.77 |

- So 2 is mostly position-carried information.
- 103 and 19n are missing structure: the known backups (19n L1H0 / L1H2; 103 MLP0 / MLP1).
- S1 finds backup groups (now larger under the constant test: 5–6 nodes), but S2 keeps only paths that are relevant
  *individually*. A backup member's paths are individually irrelevant by definition (the other member covers), so
  they never enter the structure.

**Next:**
1. S2 must add backup-group members' paths jointly.
2. Relevance speed: the constant test has no early exit and runs on all inputs; the backup-group search multiplies
   it.
3. Then the strict-reading repair loop. Decision 2026-12-01: the user chose the **strict reading**, so mean-ablation
   deletions and expressible value settings are required. Budget TBD (proposed 3× size).

**V1b fixes 1–2, before rerunning 2 / 103 / 19n (2026-12-01).**
1. **Context relevance for backup groups** (`construct.relevance(context=True)`):
   - for each member of each backup group, the OTHER members are held at their clean mean over inputs and positions
     (`PathRelevance(ablate=...)`, also honoured by `TLForward`);
   - the anchored path search reruns from the member plus the main relevant nodes (no node scan; 1,500 inputs;
     3 donor orders);
   - the member's newly relevant paths join the structure, except paths through, or consumers of, the ablated
     members.
2. **Faster constant test:** a fixed sample of ≤ 2,000 inputs with early exit once relevant.

**Prediction:**
- 19n / 103 pass the pre-check: their backups enter as context paths.
- 2 might still need per-position constants (per-position means gave 0.89).

**V1b 19n diagnosis and fix 3 (2026-12-01).**
- With context relevance, 19n grew 15 → 41 paths, but the pre-check stayed at 0.77.
- Culprit test (restricted network, one consumer at a time given its exact input): no single consumer restores it.

| consumers given their exact input | agreement |
|---|---|
| all heads' q / k | 0.92 |
| everything | 1.00 |

- The loss is **redundancy within consumers**: several sources feed a head's q / k, each irrelevant alone. Most program
  heads had only `wpe` as q / k input.
- **Fix: consumer completeness** (`construct.complete`). For every consumer in the structure, replace everything
  outside its config paths with its constant, jointly. If that changes more than δ, greedily add the first-order
  source that most reduces the effect (≤ 6 per consumer), close, and repeat.
- S1 results are now cached (`s1_cache.json`, `V1_REUSE_S1=1`).
- 2 was restarted under the new code; 103 continues in S3'.

### V1b results after context relevance + consumer completeness (2026-12-01)
| model | size | pre-check | relevance s | outcome |
|---|---|---|---|---|
| 103 | 75 (was 14) | 0.9997 (was 0.48) | 1249 | stage-3 acc 1.0; S3' 107/124 tests, 54/59 fitted. Fails: swap L0H0 0.68, delete_line mlp-0 0.78, delete_output L2H0-mlp-1 0.79, delete_output L2H0-mlp-0 0.89, delete_line L0H0-wte 0.90; all 12 value settings on L0H0-wte (0.50-0.83). Ceilings uninformative (term values too many, groups < 5). |
| 19n | 41 | 0.7727 (unchanged) | 745 | pre-check failed. `complete` added NOTHING: per consumer, the joint constant-replacement of the rest is <= delta on the exact network. |
| 2 | 1488 | 0.8777 | 3736 | pre-check failed; `complete` added nothing either. |

Finding: consumer completeness measured on the exact network is the wrong test. Each consumer's leftover input is harmless
alone; inside the program the stand-in errors compound (19n: one consumer exact <= 0.87, all q/k exact 0.92).
Fix 2 (`construct.repair_precheck`, on by default, `V1_REPAIR=0` disables): greedy on the pre-check itself, i.e.
(1) oracle per consumer (exact full input) -> top 3 consumers; (2) oracle per (consumer, first-order source): stand-in
= mean(rest - src) + exact src; (3) add the best source's leaf paths, close, rebuild; until agreement >= gate + 0.01,
no gain, or 12 rounds. Log in structure.json["repair"]. Rerun 19n and 2 with the S1 cache.

### 19n after pre-check repair (2026-12-01)
Repair: 3 rounds, 41 -> 64 paths, pre-check 0.7711 -> 0.92 (sample) / 0.9161 (3000).
- r0: L1H2.k += mlp-0 (1 path): 0.771 -> 0.879.
- r1: lm_head += L1H0 (10 paths): 0.879 -> 0.881. The oracle predicted 0.958; the gap is because the oracle gives the
  head its exact output, while the added head runs on its own stand-ins.
- r2: L0H1.k += wte (1 path): 0.881 -> 0.920.

S3': 67/69 tests pass, 43/44 fitted. Fails:
- delete_output mlp-0: 0.58 (fitted).
- value L0H3-wte 0: 0.90 (just under tolerance).

Total 1059 s with S1 cached.
TODO: score candidates by actually adding them (or by a discounted oracle), and prune additions with low gain after the
gate is reached (r1 cost 21 of the 23 added paths for +0.2 pt).

### Query/key path tests (2026-12-01)
New tests in S3', on by default (`QK_TESTS=0` turns them off):
- `delete_q l h p` / `delete_k l h p`: replace path p in head (l,h)'s query (or key) input with its constant mean over
  inputs AND positions, on both sides. The per-position mean would make position paths untestable.
- Program side: alias the activation for that head's q/k read only (attention_forward wrapper).
- All q/k tests are fitted.

Model 14 (fit unchanged, output weights refitted):
| | without q/k tests | with |
|---|---|---|
| all tests | 59/63 | 66/74 |
| fitted tests | 38/38 | 46/49 |

The 11 q/k tests before the refit: 6 at ~1.0, the rest 0.21-0.44. After the refit, two still fail:
- delete_k L0H0 wte: 0.63;
- delete_q L0H0 wpe: 0.68.

Adding them to the fit costs:
- delete_output L1H2-mlp-0: 0.96 -> 0.84;
- value L0H1-wte 2: 1.0 -> 0.83.

So model 14 is no longer a full pass. Its attention (L0H0) does not match the network's when an input of the head is
held constant. The program's other q/k inputs are a single stand-in constant, while the network's are exact.
Run time was 31 min, with model 2's repair sharing the CPU.

## M1: merging redundant components (option 2 of Q37), planned 2026-12-05
**Question:** what happens if a group of redundant components becomes one program line, with tests at the group level?
The user has not decided whether the program should describe variables (merged) or storage (separate). This is to see.

**Caveat found before starting.** S1's "backup groups" are not copy sets. They are greedy-minimal sets of individually
irrelevant nodes whose joint swap is relevant:
- 103: two groups, of 6 and 5 nodes, across 3 layers, one with an MLP;
- 19n: 4 pairs, one head + MLP;
- 2: 3 groups of 3-6 nodes.

Such a set can be a chain (A feeds B), complementary pieces, or real copies. Only copies can merge into one line.

**Phase 1 (diagnostic, `scripts/m1_redundancy.py`).** Per pair (A, B) inside each group:
- swap effects: A alone, B alone, A and B jointly; redundancy = joint - max(single);
- copy score: R^2 of a linear map A -> B and B -> A over inputs x positions (same information?);
- reads: does B read A (A is a relevant source of one of B's inputs)? That would be a chain, not a copy;
- same layer and both heads: attention similarity (mean total variation distance of attention rows).

Classification of a pair:
- copy: joint relevant, each alone not, R^2 >= 0.9 both ways;
- chain: B reads A;
- complementary: otherwise.

Models: 19n, 103, 2 (14 and 24 have no groups).

**Phase 2** (only for copy pairs):
- merge into one line = sum of the members' paths, intervened jointly;
- per-member tests replaced by group tests;
- report size (paths, lines), pre-check and test pass rate vs current.

### M1 phase 1 results (2026-12-05)
Only ONE real copy pair, in 19n: L0H1 / L0H3.
- Swap either alone: 0. Swap both: 0.79. R^2 0.97 / 0.96. Attention distance 0.25.
- Every other pair in 19n, 103 and 2 is complementary.

| model | other groups | joint swap / constant effect | R^2 |
|---|---|---|---|
| 19n | 3 pairs | 0.02-0.05 | 0.27-0.64 |
| 103 | 2 groups (6 and 5 members) | 0.11 and 0.009 | mostly < 0.6 |
| 2 | 3 groups | about 0.01 each | |

In 103 and 2 the groups are sets of weak components that matter only together, around delta. They are not backups.
Merging cannot shrink these programs. Phase 2 applies only to 19n's L0H1+L0H3.

## M2: intervention-aware constant folding (option 1 of Q37), planned 2026-12-05
**Fold.** Remove a path from the structure; its contribution joins the stand-in constant (global mean).
**Test list.** FIXED from the original structure.
- A folded path's tests still run on the network.
- On the program side they are no-ops.
- So a fold is accepted only if the path is constant (irrelevant) under the whole test family.

**Acceptance.** Every test t keeps agree_t >= min(TOL, agree_t before) - 0.005. Checked jointly: greedy, cumulative.
**Order.** Paths by clean variability (std of the contribution / mean norm), smallest first.
**Surrogate.** Restricted network with global means: clean, swaps, output deletions, line deletions, value settings.
Not yet the q/k tests.
**Then.** Decompile the folded structure and run S3' (with q/k tests) for the real numbers.
**Models.** 14, 24, 19n, 103 (2 has no passing structure).
**Script.** `scripts/m2_fold.py`.

## M3: read rank of each path (option 3 of Q37, diagnostic), planned 2026-12-05
For each (reader, path) in a V1 structure:
1. collect the path's contribution over inputs x positions, minus its global mean;
2. project it through the reader's matrix:
   - W_Q / W_K / W_V of the head;
   - W_in of an MLP;
   - for the unembedding, W_U on the answer columns, centred across classes (only logit differences matter);
3. measure:
   - share = the path's projected variance / the reader's whole projected input variance;
   - r90 / r99 = number of directions holding 90% / 99% of the path's projected variance.

Rank 0 (share < 1%): the reader sees a constant, so the path is foldable. Rank 1-2: a nameable low-dimensional variable.

Models: 24, 14, 19n, 103 (V1 structures), and 2 (pre-repair structure, 1488 paths). Also on the M2-folded
structures once available. Script: `scripts/m3_readrank.py` -> runs/M3/<model>.json.

### M2/M3 results so far (2026-12-05)
**Bug fixes on the way.**
- Value lists are now derived from the routes still in use. The first pass folded head value inputs that the surrogate
  never reads; 14 came out at 8, wrong.
- An MLP with no inputs is a constant, so its routes fold too. Otherwise the decompiler crashes (KeyError mlp-0).

**Folding on the surrogate** (fixed test list from the unfolded structure):
- 14: 44 -> 11 paths. 100/113 tests pass both before and after.
- 24: 8 -> 6 paths. Only position folds out of L0H0's q/k.

Folded 14 (11 paths):
- a = L0H0, query by position, key by position + token, copies token + position;
- m = MLP0(a);
- b = L1H2, attention by key position only (no query input), copies m;
- answer <- m + b.
L0H1-3 are gone, along with 10 of 12 output routes.

**Real fit** (decompiler stage 3 + S3' with q/k tests):
- 14 folded: stage-3 accuracy 1.0, pre-check 0.9997, 10/13 fitted tests pass. The 3 failures are the SAME as in the
  unfolded program (46/49): delete_k L0H0 wte 0.55 (was 0.63), delete_q L0H0 wpe 0.68, delete_output L1H2-mlp-0 0.84.
- 24 folded: pre-check 1.0, 5/8 fitted tests. Failures: delete_line mlp-0 0.82 (as before), plus the new q/k tests on
  L0H0 (0.64, 0.71).
- Caveat: S3' builds its tests from the program it fits, so the folded programs are checked on 18 / 13 tests, not the
  original 74 / 11. The dropped tests (those on folded paths) were checked only on the surrogate.

**Suspected bug.** Value settings on L0H0-wte give EXACTLY 0.0 for categories 1-4 (14, in both the original and the
folded program) and for category 3 (24). That looks like a category / id mapping error in the value test, not a real
mismatch. To check.

**M3 read rank** (r90 counts; rank 0 = share < 1%):

| model | paths | rank 0 | rank 1 | rank 2 | rank 3+ |
|---|---|---|---|---|---|
| 24 | 8 | 0 | 3 | 5 | 0 |
| 14 | 44 | 21 | 23 | 0 | 0 |
| 19n | 64 | 22 | 8 | 13 | 21 |
| 103 | 75 | 30 | 4 | 11 | 40 |
| 2 (pre-repair) | 1488 | 1393 | 0 | 12 | 83 |

Model 2: 94% of its paths are rank 0, i.e. the reader sees them as constant. Folding should shrink it massively.

## Value-test check (2026-12-05): not an id bug; the test is off-distribution and all-or-nothing

Suspicion: value settings on L0H0-wte score exactly 0.0 (model 14, categories 1-4; model 24, category 3).

`DIAG=1 v1_interv_fit.py 14` prints each side's answer counts under every test (3000 inputs x 9 positions):

| setting L0H0's token line to | network answers | program answers |
|---|---|---|
| BOS (cat 0) | all 2 | all 2 |
| PAD (cat 1) | all 4 | all 7 |
| a (cat 2) | all 9 | all 8 |
| b (cat 3) | all 1 | all 0 |
| c (cat 4) | all 1 | all 0 |

- The token-id mapping is right: BOS agrees exactly, and the program-side vector follows the program's own LN + V + O path.
- Each setting makes the answer the same for every input, so a score is 0 or 1. It is one observation, not 3000. The per-size bounds must count it as one.
- The states are unreachable. The setting replaces BOS's share of the head's value too, and BOS is in every input. The network then gives answer 9, which it never gives on real inputs (clean answers are 0-8). The program is off by one there: extrapolation, not a mapping error.
- Categories include BOS and PAD, which are not input values.

Fix (not yet applied): only real input categories; keep BOS's share (the head output = attention on BOS x v(BOS) + rest x v(c), the state of the real input "c c ... c"); count each value setting as one observation.

### Value-test fix applied and rerun (2026-12-05)

Changes in `scripts/v1_interv_fit.py`:
- Categories are the real input tokens only (14: a, b, c; 24: its 3 used tokens). BOS and PAD are dropped.
- Both sides keep the head's attention on BOS: line := a_BOS * u(BOS) + (1 - a_BOS) * u(c). The program side reads its own `attn_weights-{l}`.
- Every test row now reports `answer_patterns`, the number of distinct network answer vectors on the eval inputs. This is the effective number of observations.

| program | overall before -> after | fitted | value tests failing |
|---|---|---|---|
| 14 unfolded | 66/74 -> 59/64 | 46/49 (unchanged) | L0H0 := a (0.0, 1 pattern); L0H1 := a (0.87, 8 patterns) |
| 14 folded | 11/18 -> 12/16 | 10/13 (unchanged) | L0H0 := a (0.0, 1 pattern) |
| 24 unfolded | 7/11 -> 12/13 | 9/10 | none (L0H0 := cat 3 now 0.98) |
| 24 folded | 7/13 -> 8/11 | 5/8 (unchanged) | none |

- The remaining 0.0, L0H0 := a on 14, is a single observation. The network answers 9 on every input; the program answers 8. Answer 9 never occurs on real inputs. This is still extrapolation: the other heads see the real input while L0H0 sees all a's.
- The old 24-unfolded result predates the q/k tests. Its q/k tests pass, while the folded 24's L0H0 q/k tests fail (0.64 / 0.71). Folding 24 cost those two tests.

### M2 refold with q/k tests protected (2026-12-05)

The fixed test list in `m2_fold.py` now also has:
- a constant-replacement test for every q / k path of the unfolded structure. On the network, the path is replaced by its global mean over inputs and positions. On the stand-in, the path is dropped from the consumer, which replaces it by the same mean.
- value tests with real categories and BOS's share kept (as in v1_interv_fit). Shared code changed: `repair_v1.network_answers` (q/k, BOS-share values), `restricted.py` (BOS-share values), and `repair_v1.build_tests` (real categories).

Output: `runs/M2qk/`; the old folds stay in `runs/M2/`.

- 24: **nothing folds** (8 -> 8; stand-in 12/13). The old 8 -> 6 fold broke L0H0's q/k tests.
- 14, 19n, 103: running, each followed by the real fit.

## M4: closing the intervention gaps on 14 (2026-12-05), then the edit-direction test

Folded 14 (M2qk, 14 paths), S3' real fit: 14/17 fitted. Fitted failures:
- delete_k L0H0 wte 0.64 (ceiling 0.88, missing information)
- delete_q L0H0 wpe 0.77
- delete_output L1H2-mlp-0 0.84

Held-out failures: value L0H0:=a 0.0 (an impossible state); L0H2 value tests 3/4 at 0.71.

**Scale cap (S_MAX=2).** The LP had scaled the L1H2<-L0H2-wte term by 4.7. Capped at 2: both L0H2 value tests pass again and the fitted count is unchanged. Overall 17/23 -> 19/23. Adopted.

**Diagnosis (ATT_DIAG mode of v1_interv_fit): the gap is not L0H0's attention.**

| test | L0H0 attention, program vs network (TV) |
|---|---|
| clean | 0.004 |
| delete_k wte | 0.008 |
| delete_q wpe | 0.007 |

- The query lacks wte, but in the network the query token moves L0H0's attention by only TV 0.02-0.04.
- The stand-in reproduces the failures (0.18 / 0.69 / 0.35), so they are structural. Most likely MLP0 is pushed off its clean operating point, and inputs frozen at their mean (direct wte / wpe, other layer-0 heads) start to matter.
- Side findings:
  - L0H2's attention does not match even when clean (TV 0.68): the program has no q/k for L0H2.
  - L1H2's attention is wrong under delete_k L1H2 wpe (TV 0.9), yet that test passes. Its output weight is only 0.003.

**Plan:**
1. `scripts/m4_irepair.py`: greedy intervention-aware repair on the stand-in.
   - Candidates: every excluded leaf path into q / k of program heads, MLPs and the unembedding, plus missing head bundles.
   - Tests: M2's fixed list (unfolded structure + q/k).
   - Pick the candidate with the most tests passing, provided no passing test breaks. Budget 6.
2. Real fit with S_MAX=2.
3. Edit-direction test: edit the program, map the edit to network weights, and check the network does what the edited program predicts.

## M5: variable form + formulas (Q38 options 1 and 3), lossless? (2026-12-05)

The decompiler's code generator already writes variable form (`drasp_code_noprims.txt`: each head / MLP output named once). Its primitive matcher (`drasp_code.txt`) replaces score matrices with named formulas (e.g. `k==q`) and MLPs with converted tables.
- Variable form is a re-rendering of the same computation, so it is lossless by construction. Measure only the line count.
- Formulas are accepted at acc_match >= 0.9 / 0.95 (clean only); KL rose in earlier runs. Not known to be lossless, and never checked under interventions.

Plan:
- A. `postprocess.py` on folded 14 (M2qk) and repaired 14 (M4). Report:
  - paths -> variable-form lines -> formula lines;
  - per formula: exact (same attention pattern / table on every input) or approximate;
  - clean acc / KL after substitution.
- B. Run the formula-substituted program through the S3' test suite (v1_interv_fit). Lossless = the same answers as the unsubstituted program on every input, clean and under every test.

### M4 result on 14 (2026-12-05)

`m4_irepair.py 14 runs/M2qk/14/structure.json` on the stand-in: 14 -> 16 paths, 102 -> 106/109.

| step | fixed |
|---|---|
| + wte -> L0H0 q | value L0H0-wpe=6, value L0H0-wpe=9, delete_k L0H0 wpe |
| + wte -> L1H2 k | delete_k L1H2 wpe |

- delete_q L0H0 wpe 0.18 -> 0.64 and delete_k L0H0 wte 0.35 -> 0.62: improved but still failing. No single path adds a pass.
- Correction to the M4 diagnosis: the query token does matter. A small change in attention (TV 0.02) flips answers downstream.

Real fit (S_MAX=2): 16 paths, pre-check 0.9997, **17/19 fitted** (was 14/17), 22/25 overall.
- Now passing: delete_output L1H2-mlp-0, and the new q/k tests.
- Remaining failures:
  - delete_k L0H0 wte 0.54 (ceiling 0.88, missing information);
  - delete_q L0H0 wpe 0.77 (refittable);
  - value L0H0:=a 0.0 (impossible state).

### S3' variants on folded 14 (2026-12-05)

| variant | overall | fitted | notes |
|---|---|---|---|
| default | 17/23 | 14/17 | term scale 4.7, breaks 2 L0H2 value tests |
| S_MAX=2 | **19/23** | 14/17 | adopted |
| FIT_VALUES=1 | 17/23 | 17/23 | worse: delete_output L1H2-mlp-0 0.84 -> 0.25; delete_k L1H2 wpe, value L0H2 2 also fail |
| both | 17/23 | identical to FIT_VALUES (the cap does not bind) | |

Fitting the value tests hurts. The unsatisfiable impossible-state test (L0H0:=a) pulls the LP away from the others. Keep value tests held out, and use the cap.

### M5-A result: folded 14 (2026-12-05)

`postprocess.py` on a copy of the fit (`runs/M2qk/14/v1/fit_pp`).

| form | size | clean agreement with network | KL |
|---|---|---|---|
| path list | 14 entries | 0.99996 | - |
| variable form (noprims) | 12 statements (16 lines) | 0.99996 (same computation) | - |
| formulas (prims) | 8 statements (11 lines) | 0.99933 | 0.0026 |

- Variable form is lossless but no shorter than the path list on this shallow model (as Q38 predicted).
- Formula form saves 4 statements. It is not strictly lossless: 0.06% of inputs change answer.
- The savings come from deletions, not abstraction:
  - L0H0's key-only selects became uniform (exact: answers unchanged);
  - the L0H2 -> L1H2 -> answer term was zeroed (`uniform_zeros` on the unembedding). That term is what carried the L0H2 value tests, so its tests become no-ops.
- Formulas found:
  - L0H0 = rounded tables ⓐ / ⓑ: query position 0 -> BOS, every other query avoids BOS. In words: "attend uniformly to real tokens (not BOS)", i.e. L0H0 computes token frequencies so far.
  - L1H2 = `k is last` (gradually_bigger).
  - Unembedding of the L1H2-mlp term is about 0 (entries about 0.01).
- **MLP0 not converted** ("no MLP is replaced"): the core computation is still an opaque `mlp(a1 + a2)` read directly as the answer. Formulas did not reach it.
- The formula form is over discrete token / position ids. q/k constant-replacement tests (mean embedding) cannot be stated in it. Swaps, value settings and deletions can.

Next (M5-B): intervention check of the formula program; a closed form or table for MLP0 (its inputs are token frequencies + mean position, a finite set).

### M2qk real fits: 19n and 103 (2026-12-05)

| model | paths | pre-check | fitted | overall | failing fitted |
|---|---|---|---|---|---|
| 19n folded | 64 -> 48 | 0.917 | 47/48 | 59/60 | delete_output mlp-0 0.58 |
| 103 folded | 75 -> 36 | 0.9999 | 29/35 | 29/46 | swap L0H0 0.62; delete_q L2H0 mlp-1 0.28; delete_line mlp-0 0.82; delete_output L2H0-mlp-1 0.74; delete_q L0H0 wte 0.89; delete_line L0H0-wte 0.90 |

- 103: all 11 L0H0 value tests fail (0.52-0.83, held out).
- The unfolded results (19n 43/44, 103 54/59 fitted) predate the q/k and value-test changes, so they are not comparable yet. Rerunning unfolded S3' with the current tests (S_MAX=2).

### M2qk check: unfolded 19n / 103 refit on the current test list (S_MAX=2) — 2026-12-05
Fair comparison for the M2qk folds (same tests: corrected value tests + q/k tests).
- 19n unfolded (64 paths): 62/63 fitted, 77/78 overall. Only failure: delete_output mlp-0 0.58 — identical to the folded (48-path) program.
- 103 unfolded (75 paths): 70/75 fitted, 114/130 overall. Failures: swap L0H0 0.63, delete_line mlp-0 0.83, delete_q L0H0 wte 0.88,
  delete_q L2H0 mlp-1 0.29, delete_output L2H0-mlp-1 0.75, all 11 L0H0 value settings 0.52–0.86 (held out).
  Folded (36 paths): swap L0H0 0.62, delete_q L2H0 mlp-1 0.28, delete_line mlp-0 0.82, delete_output L2H0-mlp-1 0.74, L0H0 values 0.52–0.83.
**Conclusion: folding cost nothing on 19n or 103; the 103 failures pre-exist in the unfolded program.** Next: M4 intervention-aware repair on folded 103.

### M4 on folded 103 (plan) — 2026-12-05
Run m4_irepair.py on runs/M2qk/103/structure.json (budget 6). Then real S3' fit (S_MAX=2) of the repaired structure.
Expectation: the L0H0 swap / L2H0 q failures are "missing information" in the stand-in → adding a q/k path should fix some; value settings on L0H0 may stay.

### M5-A2: MLP0 of folded 14 as a closed form — 2026-12-05
Task 14 = count of 'a' (length 9, all 3^9 = 19683 inputs). Program (runs/M2qk/14/v1/fit_pp) answers count_a at every position (0.99995).
Replace mlp-0's output by the mean output per key (scripts/m5/mlp0_table.py, PROGRAM_DIR=runs/M2qk/14/v1/fit_pp), agreement with the program:
| key | rows | vs program | vs network |
|---|---|---|---|
| count_a (all positions incl. BOS) | 10 | 0.185 | 0.185 |
| A[count_a] + G[pos] (additive) | 20 | 0.692 | |
| alpha + beta*count_a at pos>=1 (linear) | 2 | 0.889 | |
| count_a at pos>=1, **one constant at BOS** | 10+1 | **1.00000** | 0.99995 |
| count_a x pos | 110 | 1.00000 | 0.99995 |
**Lossless formula: `m1 = TABLE[count(token == a)]` for non-BOS positions (10 rows), constant at BOS.** The BOS position was what broke
the count-only key. Not linear in count. With logits2 = project(m1, inp==out) this is m1 = count_a as a categorical variable,
i.e. the program reads: `prediction = count(token == a)`. Caveat: fixed length 9, so frequency and count coincide.

### M4-L: locate what "delete_k L0H0 wte" needs on 14 (plan) — 2026-12-05
The failure is structural, not fitting: the network-space stand-in of the repaired 16-path program also fails it (0.61; real fit 0.54).
L0H0's attention already matches the network under this test (TV <= 0.008), so the missing information is downstream.
M4 never tried a consumer that is absent from the program (14 has no MLP1) and refused trades that break another test.
scripts/m4_locate.py: on the stand-in, score every single addition (incl. new "MLP bundles": a missing MLP with all its leaf
inputs, read by the unembedding) on the target test, list what each breaks / fixes; then pairs of the 8 best.

### M5-C: loops / functions on the larger models — 2026-12-05
Attention profiles by relative offset (network, 2000 inputs) + structure of the folded programs.
- **103 (swap consecutive pairs):** all four layer-2 heads attend ~one-hot (0.997) to partner(i) = i+1 (i odd), i-1 (i even),
  i (last). Replacing their attention by that closed form (scripts/m5/partner_103.py) keeps network answers: 0.99999 per
  position, 0.99990 per sequence (all 20000 inputs). L2H0's 10x10 attention table -> one-line function. The program's
  q/k reads of mlp-1 in L2H0 are then unnecessary for clean answers (cf. failing delete_q L2H0 mlp-1 test).
- **19n (dedupe):** L0H0 = previous token (offset -1, 0.80). L0H1/L0H3 are smeared (no clean offset). L0H0/L0H1/L0H3
  share an input signature (q,k: tok+pos; v: tok+pos) -> a loop over heads would shorten declarations only, not content.
- **Loops:** fixed-depth 2-3 layer nets with distinct weights per layer have no repeated body; loops only help for weight
  sharing across layers or iterative tasks. Functions = closed forms of tables (partner, prev, count) are the real win.
- **Factoring by linearity (variables):** 103 lm_head: 6 of 8 terms go through L2H0 -> y = aggregate(partner, v = sum).

### M5-D: lossless rewrite checks on the networks (scripts/m5/rewrite_checks.py) — 2026-12-05
Replace one component of the NETWORK by a closed form / small table (mean output per key), all 20000 inputs, agreement with
the unmodified network (per position / per sequence).
**103 (swap pairs):** MLP0 := table[pos] 0.99999/0.9999 (tok alone 0.31; parity 0.43); MLP1 := table[pos] 0.99999/0.9999;
MLP2 := ONE constant 1.0/1.0 (dead). All together + layer-2 heads := partner(q): 0.99998/0.9998.
=> 103's three MLPs are position lookups or a constant: they fold into the position embedding / a bias. No opaque MLP left.
**19n (dedupe):** MLP0 := table[tok, prev tok] (13 rows) 1.0/1.0 (tok only 0.75; tok==prev only 0.51; tok,pos 0.79).
L0H0 := hard previous-token alone 0.953/0.336, but together with MLP0 := table[tok, prev]: 1.0/1.0
(L0H0's soft leakage only matters through MLP0, which the table absorbs).
Not yet done: same rewrites inside the PROGRAM, and the intervention tests on the rewritten program.

### M5-E: intervention tests on the rewritten twins (plan) — 2026-12-05
Twin = network with the M5-D rewrites (103: MLP0/MLP1 := table[pos], MLP2 := const, all layer-2 heads := partner;
19n: L0H0 := hard prev, MLP0 := table[tok, prev] with prev = the token L0H0 points at). Compare twin vs original network
under the same interventions on every head and MLP: swap (donor input), delete (mean output), value (layer-0 head token
line := c, BOS share kept). Per-position agreement, TOL 0.9, plus per-sequence. 3000 inputs, fixed donors.
19n: delete L0H0 is not expressible in the table form (no category for "average") -> reported as out of scope, not scored.

### M5-E result — 2026-12-05 (scripts/m5/twin_tests.py; runs/M5/<m>/twin_tests*.json)
**19n twin** (L0H0 := hard prev, MLP0 := table[tok, prev]): 32/32 scored tests pass; delete L0H0 out of scope (1).
**103 twin**, all rewrites: 59/75. Ablating rewrites (DROP=...):
| rewrites kept | passing | failing |
|---|---|---|
| all (partner, MLP0/1 := table[pos], MLP2 := const) | 59/75 | swap L0H0, swap/delete L2H0, delete MLP0/1, all 11 L0H0 value settings |
| partner + MLP2 const (MLP0/1 kept) | 72/75 | delete L2H0 0.64, delete MLP0 0.41, delete MLP1 0.75 |
| MLP2 const only | 74/75 | delete L2H0 0.64 |
Reading: rewrites that are exact on clean inputs are NOT automatically faithful under interventions.
- MLP0/MLP1 ignore tokens on real inputs, but react to L0H0 when it is swapped / set -> position tables break 13 tests.
- MLP2 is constant on real inputs but reacts when L2H0 is deleted.
- partner(q) attention is faithful to swaps and value settings, but the network's layer-2 attention moves when MLP0/MLP1
  are deleted (it reads them in q / k) -> 2 tests.
Rule (Q38): a rewrite is admissible only if it passes the intervention tests, not just clean agreement.
**14 with the 3 added paths (20 paths), real fit S_MAX=2:** 20/22 fitted, 25/28 overall. delete_k L0H0 wte stays 0.54
(ceiling 0.88 -> 0.90): the stand-in fix (0.92) does NOT carry over to the fitted program. delete_q L0H0 wpe 0.77 (stand-in
search found no non-breaking fix: best L0H1-wpe -> MLP0 0.87, breaks 5).

### M6: edit-direction test on 19n (plan) — 2026-12-05
Question: if we edit the PROGRAM and translate the edit into NETWORK weights, does the edited network do what the edited
program predicts? Program = 19n twin (L0H0 := hard prev; MLP0 := table[tok, ptr], ptr = token L0H0 points at; rest network).
Task: out_i = tok_i unless tok_i == tok_{i-1} (then blank, shown as 'a').
Edits (program side -> weight mapping, both closed form, no training):
- E1 attention: L0H0 points 2 back instead of 1. Program: L0H0 := shift(-2). Weights: new W_Q of L0H0 by least squares
  so that every query looks like the old query one position earlier (wpe[i] W_Q' = wpe[i-1] W_Q, wte W_Q' = wte W_Q).
- E2 table: b and c count as equal. Program: rows (c,b) := (c,c), (b,c) := (b,b). Weights: min-norm change of MLP0 W_out so
  that the mean hidden activation of each of the 13 (tok, prev) keys maps to its (edited) table row.
- E3 table: 'a' is never a duplicate. Program: row (a,a) := row (a,b). Weights: as E2.
Metrics per edit (all 20000 inputs): effect size (fraction of positions where the edited program's answer changes),
agreement edited network vs edited program (per position, per sequence, and on the changed positions only).
Pass: agreement >= 0.9 on changed positions.

### M6 result: edit-direction test on 19n — 2026-12-05 (scripts/m6_edit_19n.py, runs/M6/19n/edits.json)
Unedited twin vs network: 1.0. All 20000 inputs x 14 positions. "changed" = positions where the edited program's answer
differs from the unedited program's.
| edit | weight mapping | effect | agree (changed) | agree (all pos) | per seq |
|---|---|---|---|---|---|
| E2 b and c count as equal (2 table rows) | min-norm MLP0 W_out (closed form) | 20.5% | **0.996** | 0.999 | 0.989 |
| E3 c is never a duplicate (1 row) | min-norm MLP0 W_out | 10.1% | **0.924** | 0.988 | 0.844 |
| E1 L0H0 points 2 back | least-squares W_Q (closed form) | 28.5% | 0.758 | 0.857 | 0.063 |
| E1b same | optimise only L0H0 q/k to the program's pattern (no answers used) | 28.5% | **0.914** | 0.895 | 0.098 |
- E1 (closed form): edited head only 53% on i-2 (shifted queries see keys never seen in training); E1b: 99.7% on i-2.
- E1b residual: on positions the program says are UNCHANGED, the edited network changes ~11%. Reading: L0H1/L0H3 also carry
  some previous-token information (smeared heads). On real inputs it agrees with L0H0, so MLP0 = table[tok, prev] is exact;
  after the edit they disagree and the network's MLP0 sees both. The twin hides this redundancy.
- The original E3 ('a is never a duplicate') had zero effect: a duplicate's blank output is shown as 'a'. Replaced.

### M4-G: gradient refit on the 20-path 14 program under the intervention tests (plan) — 2026-12-05
Stand-in fixes for delete_k L0H0 wte did not carry over to the fitted program (fitted constants / LN vs global means).
v1_interv_fit gradient mode trains the program's stand-in constants + q biases (+ MLP0 weights with FIT_MLP=1) on
clean + swaps + line deletions + q/k tests (CE vs network answers); held out: output deletions, value settings.
Runs: runs/M4/14_20/v1/interv_fit_G.json (constants only), interv_fit_GM.json (FIT_MLP=1). 300 steps.

### M6-S: systematic edit suite on 19n (plan) — 2026-12-05
Why: interventions are point edits of VALUES; edits of RULES create value combinations no intervention does (M6 E1b:
L0H0 says tok[i-2] while L0H1/L0H3 still say tok[i-1]). The swap L0H0 test saw it faintly (0.968 per position, 0.55 per
sequence) and passed on the per-position bar. So: enumerate the program's edit space and test all of it.
Families (program edit -> weight mapping):
- T: every table row := every other row (13 x 12 = 156); min-norm MLP0 W_out on the 13 key means.
- A: L0H0 attention := look n back (n = 0, 2, 3, 4, 5) or BOS; optimise only L0H0 q/k to the program's pattern.
  (uniform is not expressible: the table needs one pointed-at token.)
- Z: switch off each other head (zero its output) on both sides (L0H0 off is not expressible, as for delete).
Scored per edit: effect, agreement on changed positions (pass >= 0.9), all positions, per sequence. Grouped: pass count,
Clopper-Pearson 95% bounds on the pass rate; pooled agreement. No-effect edits counted separately.

### M4-G result — 2026-12-05
| variant | passing | trained | delete_k L0H0 wte | delete_q L0H0 wpe |
|---|---|---|---|---|
| LP fit (S_MAX=2), 20 paths | 25/28 | 20/22 | 0.54 | 0.77 |
| **G: gradient, constants + q biases + output scales** | **26/28** | 17/18 | **0.942** | 0.773 |
| GM: + MLP0 weights (drift 7.7%) | 25/28 | 16/18 | 0.865 | 0.773 |
G closes the key-token gap: the 3 added paths + refitted stand-in constants. All held-out tests pass except value L0H0:=a
(impossible state). Caveat: G's output scales are uncapped (L1H3 term x7.06, L1H2-L0H2 x2.28) vs S_MAX=2 in the LP fit.
delete_q L0H0 wpe stays at 0.771-0.773 in every fit (LP, G, GM): unaffected by constants, scales or MLP0 -> structural.

### M6-S result: systematic edit suite on 19n — 2026-12-05 (runs/M6/19n/suite.json, redundancy.json)
| family | edits | no effect | with effect | pass (agree on changed >= 0.9) | CP95 pass rate | pooled agree (changed) | mean per-seq |
|---|---|---|---|---|---|---|---|
| T table rows (min-norm W_out) | 156 | 77 | 79 | **74** | [0.858, 0.979] | **0.969** | 0.925 |
| A L0H0 attention (q/k optimised) | 6 | 0 | 6 | 2 | [0.043, 0.777] | 0.655 | 0.113 |
| Z other head off (both sides) | 7 | 7 | 0 | - | - | - (agree 1.0 everywhere) | 1.0 |
T fails (5) are all near the bar (0.875-0.893). A by edit: look 0 back 0.962, 2 back 0.914, 3 back 0.805, 4 back 0.721,
5 back 0.634, BOS 0.027 -> degrades with distance from the trained pattern; heads reach >= 0.996 of the target pattern.
**Correction of M6 E1b reading:** redundancy via L0H1/L0H3 is NOT the cause. Switching them off on both sides makes
agreement worse (2 back: 0.914 -> 0.733 with L0H1+L0H3 off; 0.565 with L0H1-3 off). New hypothesis: MLP0 reads more
than (tok, pointed-at token): e.g. the POSITION content of L0H0's value (L0H0 v reads wte AND wpe) and the position
itself. On real inputs all are functions of (tok, prev); edits decouple them and the table's key choice is exposed.
Next: probe MLP0 directly with independently varied (tok, pointed-at token, pointed-at position, own position).

### M4-Q: localizing 14's query-position gap — 2026-12-05 (scripts/m4_qgap_localize.py, m4_bundle_mlp.py)
- Complete layer-0 head bundles (L0H1/2/3 with q/k/v) into MLP0: query-position test stays 0.64 on the stand-in.
- Network under 'L0H0 query position := mean': mean attention change ~0 (max 0.24), but answers change at 23.5%:
  EVERY count-2 input -> 1, every count-8 -> 9. The program instead flips count 5 -> 7.
- Clean logit margins per count: 5: 23, 2: 43, 8: 64, others 90-2190. The intervention tips over the narrowest classes;
  which one tips depends on the logit geometry, which the program matches in argmax only (clean KL 0.048).
=> not missing information: a decision-margin effect. Every fit stuck at 0.771-0.773 = all non-count-2/8 positions.
**M4-G with scale cap (S_MAX=2, gradient fit now clamps scales):** 26/28, delete_k L0H0 wte 0.901 (uncapped 0.942),
query-position 0.773, value L0H0:=a 0.0; both capped terms at 2.0. The fix holds with the cap, but only just above the bar.

### M4-M: margin-matching refit on 14 (plan) — 2026-12-05
Query-position failure = decision-margin effect (M4-Q). New LOSS=logit in the gradient fit: MSE between the program's
centred logits (one learned global scale) and the network's centred logits / their std, + 0.1 x CE on answers. Same
trained tests, S_MAX=2. Does matching logit shape make the program tip the same close races (count 2 -> 1, 8 -> 9)?
Output: runs/M4/14_20/v1/interv_fit_Glogit.json.

### M6-P / M6-SE: why 19n attention edits fail — 2026-12-05 (scripts/m6_mlp0_probe.py, m6_soft_edits.py, runs/M6/19n/)
- Probe with an EXACT hard redirect of L0H0 (table built in the same hard regime): network vs table prediction on changed
  positions 0.997 (2 back), 0.977 (3), 0.979 (5). Token content drives MLP0: moving only the pointed-at token keeps
  0.92-1.0; moving only the position content gives 0.11-0.35. => the table's key (tok, pointed-at token) is RIGHT.
- The real L0H0 is soft and token-dependent: mass on i-1 0.58-0.93 (median 0.82; a after a 0.73, b after a 0.89).
  The clean table absorbs the remaining ~20%. Hard-compiled edits (99.7% on target) leave that regime; the clean-regime
  table then mispredicts. Hard L0H0 alone vs the network: 0.953.
- Compiling edits to the averaged, position-only soft pattern fails (10-30% on target): the softness is not positional.
Reading: "MLP0 = table[tok, prev]" is exact for the clean regime only. For rule edits on attention, the program must
carry L0H0's actual soft select (its score table) and MLP0 as a function of what L0H0 outputs, or use a hard L0H0 with
the table rebuilt in the hard regime (clean agreement then 0.953 < 1).

### 103: why partner(q) fails 'delete MLP0/MLP1' — 2026-12-05
Network L2H0 mass on partner: clean 1.000; MLP0 deleted 0.374 (answers change 58.8%); MLP1 deleted 0.719 (25.3%).
=> MLP0/MLP1 compute the position code that L2H0 uses to find the partner (they are position tables on clean inputs).
A faithful formula: m0 = POS0[pos], m1 = POS1[pos]; L2H0 = select(q, k from (m0, m1), op = partner). 'partner' as a pure
function of pos hides that dependency. Open: MLP0/MLP1 also react to L0H0 off-distribution (twin M5-E: 13 failures).
**M4-M result:** LOSS=logit (S_MAX=2): 26/28; key-token 0.945 (best so far, capped); query-position still 0.773.
The fit's free parameters (stand-in constants, q biases, 4 output scales) cannot reshape the margins. Next: same loss
with MLP0 weights free (FIT_MLP=1) -> interv_fit_GlogitM.json.

### 103 twin variants with L2 attention computed by the network's own q/k (not the hard partner) — 2026-12-05
| rewrites kept | passing | failing |
|---|---|---|
| none (control) | 75/75 | - |
| MLP1 := table[pos] | 71/75 | swap MLP0 0.75, delete MLP0 0.40, delete L2H0 0.59, 1 value |
| MLP0 := table[pos] | 68/75 | swap L0H0 0.84, swap/delete MLP1, delete L2H0 0.60, 3 values |
| MLP0 + MLP1 := table[pos] | 59/75 | + 11 value settings |
| MLP2 := const only (earlier) | 74/75 | delete L2H0 0.64 |
Every MLP rewrite costs 'delete L2H0': with L2H0 at its mean, MLP2 becomes sensitive to the small deviations of MLP0/MLP1
from their position tables (and to its own input). MLP0/MLP1 react to L0H0 and to each other off-distribution.
=> In 103, no MLP table rewrite is intervention-faithful; readable form = 'partner' as the documented clean behaviour of
L2H0's score function on (m0, m1), MLPs kept as functions.
**M4-M with MLP0 free (LOSS=logit, FIT_MLP=1, drift 7%):** 25/28; key-token 0.868 (worse), query-position 0.773 again.
Five fits (LP, CE, CE+MLP0, logit, logit+MLP0) all give 0.771-0.773 = exactly the non-count-2/8 positions. The program
never tips count 2 -> 1 / 8 -> 9. Status: query-position test = known limit (margin effect). Best 14 program: Glogit
(20 paths, S_MAX=2) 26/28: fails only query-position (margin) and value L0H0:=a (impossible state).

### M7: admissible rewrites by construction (plan) — 2026-12-05
Goal: the decompiler only emits a readable rewrite (closed-form attention, MLP table on named variables, constant) if it
is lossless on clean inputs AND passes the full intervention suite; otherwise the component stays a function.
scripts/m7_admissible.py <model>:
1. Tests (network vs twin, 3000 inputs, TOL 0.9 per position, per-seq reported): clean; swap + delete (global mean) of
   every head and MLP; value (layer-0 head token line := c, BOS share kept) for every input token; q / k: every source
   component (wte, wpe, earlier heads, earlier MLPs) of every head's q or k input := its global mean.
2. Variables (program side): tok, pos, and per layer-0 head h: ptr_h (token at its attention argmax; pointer heads,
   clean max mass >= 0.5) or cnt_h (token counts it aggregates, rounded; spread heads). Under interventions they follow
   the head: swap -> donor's, value -> c, q/k -> from the intervened attention, delete -> MARGINALISED (the table is
   averaged over the variable's clean distribution) = the program's own deletion semantics.
3. Candidates: attention := hard positional pattern (if argmax is input-independent >= 99% and mass >= 0.95) or uniform
   over real tokens; MLP := table on key sets of size <= 2 from the variables (incl. constant), smallest table first.
4. Greedy, layer order: a candidate is accepted iff clean agreement >= 0.999 per position and every test still passes
   with all previously accepted rewrites. Report accepted / rejected with the failing tests.
5. Edit gate for accepted tables: every table-row edit (row := other row), mapped by min-norm MLP W_out on key means;
   pass if pooled agreement on changed positions >= 0.9.

### M7-14: MLP0 of 14 as count + offset (plan) — 2026-12-05
Twin = network with MLP0 replaced; full M7 suite (105 tests). Key = (pos, count of a gathered by L0H0).
V1 table, count rounded (as in M7); V2 table, count read continuously (linear interpolation between rows);
V3 table + first-order Taylor offset J_k (x - xbar_k), x = MLP0 input, xbar_k its mean for key k, J_k = MLP0's Jacobian
at xbar_k (computed from weights, nothing fitted); V4 same with the offset from L0H0's output only; V5 = V2 + V3.
Watch: qk q L0H0 wpe (margin), qk k L0H0 wte, value L0H0 := a.

### M7-14 result — 2026-12-05 (scripts/m7_mlp0_14.py, runs/M7/14/mlp0_variants.json)
First-order check on clean inputs: table alone residual 0.33%, table + Taylor 0.01%.
| MLP0 := | clean | passing | qk q L0H0 wpe | qk k L0H0 wte | value L0H0:=a |
|---|---|---|---|---|---|
| V1 table[pos, count], rounded | 1.0 | 103/105 | 0.784 | 0.533 | 1.0 |
| V2 continuous count (interp.) | 0.999 | 102/105 | 0.784 | 0.533 | 1.0 (+ qk k L1H3 mlp0 0.498) |
| **V3 table + Taylor, MLP0 input** | **1.0** | **105/105** | **1.0** | **0.999** | **1.0** |
| V4 table + Taylor, L0H0 output only | 1.0 | 105/105 | 0.984 | 0.900 | 1.0 |
| V5 V2 + V3 | 0.999 | 105/105 | 1.0 | 0.999 | 1.0 |
- Rounding was NOT the problem (V2 no better). The first-order offset J_k (x - xbar_k) carries the small shifts that tip
  the narrow-margin counts: both hard L0H0 tests pass.
- 'value L0H0 := a' passes for every table twin (count 9 -> row 9): the fitted program's failure (answers 8) was a fit
  artefact (count 9 = 1 in 19683 inputs), not the algorithm. Earlier label 'impossible state' was too strong: L0H0's
  part equals the input 'aaaaaaaaa'; only its combination with the other components is unrealisable.
- Twin here = network with MLP0 replaced (other components network functions). Cost: one d x d slope per table row (99).
**Slope sharing (runs/M7/14/mlp0_variants_slopes.json):** one slope per COUNT (10 matrices, averaged over positions):
105/105 (q-pos 0.959, k-token 0.954). One shared slope: 103/105 (0.638 / 0.533). One slope for non-BOS: 102/105.
=> readable robust form: MLP0 = TABLE[pos, count] + J_count (x - xbar_{pos,count}); the slope must depend on the count
(MLP0's steepness differs per count, i.e. per decision boundary).

### M7 v2 (plan) — 2026-12-05
Standard MLP candidates now: for each lossless key set (smallest first, up to 6): plain table; table + first-order
offset with one slope per value of each key variable; table + one slope per row. First form passing all tests (and the
table-row edit suite, now sampled to <= 200 edits for big tables) is accepted. Rerun on 14, 19n, 103.
(M7 v1 19n, runs/M7/19n_v1.log: accepted only MLP1 := constant; MLP0 table[tok, ptr0] failed qk q/k L0H0 wpe 0.796/0.835.)

### M7-14b: L0H0 attention as positional pattern + first-order token offset (plan) — 2026-12-05
A = P0 + P0 * (dS - sum_j P0 dS), P0 = softmax(S0), S0 = mean score per (query pos, key pos) over inputs, dS = S - S0
(the input's score deviation, computed from the head's q / k as in the network, so q/k tests act on it).
Variants: P0 only (positional pattern), first-order offset, second-order (exp expansion to 2nd order, renormalised).
All with MLP0 = TABLE[pos, count] + SLOPE[count] (x - xbar) (M7-14 V6). Full 105-test suite.

### M7-14b result — 2026-12-05 (scripts/m7_att_14.py, runs/M7/14/att_variants.json)
With MLP0 = count table + per-count slope:
| L0H0 attention := | attention TV vs network (clean) | clean | passing | qk q L0H0 wpe | qk k L0H0 wte |
|---|---|---|---|---|---|
| positional pattern P0 only | 0.026 | 0.817 | 16/105 | 0.889 | 0.672 |
| P0 + first-order token offset | 0.0005 | 1.0 | 103/105 | 0.784 | 0.842 |
| P0 + second-order offset | 0.00002 | 1.0 | 103/105 | 0.784 | 0.849 |
| exact softmax of the score tables (= network q/k, M7-14 V6) | 0 | 1.0 | 105/105 | 0.959 | 0.954 |
Why: score deviations from the mean are small on real inputs (|dS| mean 0.07, max 0.37) but large under the two hard
tests (max 5.0 / 4.3); there the expansion's attention error (TV 0.003-0.010) is enough to tip the steep MLP0.
=> an expansion of the softmax is not admissible; the exact softmax over the head's score tables is. Readable form of the
tables (scaled, centred per query row): real keys are near-equal; key 'a' gets +0.03-0.06 over b/c, BOS is down-weighted
for real queries (-0.26..-0.31). So: "attend ~uniformly to real tokens, slight preference for a, BOS suppressed".

### M7 v2 results + edit-mapping issue — 2026-12-05 (runs/M7/<m>.log)
- 14: MLP0 table[pos, count] + per-count slope passes all 105 tests but was rejected by the EDIT suite (pooled 0.08).
  Cause = the mapping: min-norm W_out edit cannot set 99 table rows through 32 hidden units (rank). Not a program failure.
  Fix: when rows > d_mlp/2, compile each edit by optimising all MLP weights to the edited program's MLP output on clean
  inputs (target from the program only). scripts/m7_edit_14.py, 60 sampled edits.
- 19n: MLP0 table[tok, ptr0] fails qk q/k L0H0 wpe in all forms (best: + slope per tok, 1 fail 0.891, per-seq 0.21);
  MLP1 := constant accepted. Final 105/105, min 0.935, per-seq min 0.399.
- 103: MLP0 table[pos] fails 6 tests plain; with slopes not lossless (0.994). Run continuing.

### M7-14c: compiling table edits into 14's MLP0 — 2026-12-05 (scripts/m7_edit_14.py, m7_edit_realize_14.py)
Edit 'count 3 := count 4' (all positions): program then answers 4 on 28.7% of positions. Network compile attempts:
| mapping | fit | reach on count-3 inputs (median, 1 = target) | net == prog on changed |
|---|---|---|---|
| min-norm W_out (M7 v2) | 99 rows through 32 units: rank-limited | - | 0.08 pooled over 175 edits |
| optimise all MLP0 weights, MSE (300 / 3000 steps) | 1.7% / 1.2% | 0.21 | 0.0 |
| + logit-weighted loss (1000 steps) | 3.1% | - | 0.0 |
| add 4 / 16 new units (original frozen), optimise them | residual 0.72 / 0.70 | 0.28 / 0.30 | 0.0 |
60-edit sample with whole-MLP optimisation: 52 with effect, 0 pass. The edited network keeps answering 3: the edit is
NOT REALISED at MLP0 (reaches ~20-30% of the change). So the edit test here measures the compiler, not the program.
Count-3 inputs sit between count 2 and 4 along MLP0's input direction; a non-monotone change needs a sharp bump that
gradient fitting from these inits does not find. Needed: (1) score edits only when realised at the edited component
(reach >= 0.9), report unrealised separately; (2) a constructive compiler (Tracr-like bump units along the count
direction) for table edits.

### M7 v2 result: table + slope as a standard candidate, all three models (2026-12-05)
Logs: runs/M7/{14,19n,103}.log; results: runs/M7/<m>/admissible.json. Every final program passes all of its intervention tests (14: 105/105, 19n: 105/105, 103: 243/243), but only because almost nothing was rewritten.
- **14.** MLP0 = table[pos, cnt0_2] + slope per count passes all 105 tests with clean agreement 1.0. The edit gate then rejects it: pooled 0.082, 11/175 edits pass. M7-14c showed this is a compiler-realization failure, not a program failure. No other candidate survives the intervention tests:
  - L0H0 uniform attention is not lossless (0.78);
  - table[pos, cnt] without a slope fails the q/k L0H0 tests;
  - the best MLP1 tables fail 'value 0 0 2' (0.0) and 'qk k 1 3 mlp0' (0.68).
  **Accepted: none.**
- **19n.** Accepted: MLP1 = constant. MLP0 table[tok, ptr0] + slope per tok fails only 'qk k 0 0 wpe' (0.891).
- **103.** Accepted: none. Every MLP0/1/2 table form that is lossless fails 'delete head 2 0' (0.59–0.83), as in M5. No attention candidate was proposed: partner(i) is not a fixed-offset pattern, so the generator never offers it.
- **Takeaways:**
  1. The edit gate must score only realized edits, otherwise it vetoes 14's correct form.
  2. The attention candidate generator should include partner(i) (lossless from M5).
  3. 103's 'delete head 2 0' is the common blocker for all MLP rewrites there.

### M7 v3 plan: edit gate scores only realised edits; positional attention measured on answer positions (2026-12-05)
- **Decision (user, 2026-12-05).** 'Set L0H0 to a' (value 0 0 a) counts as a required test. It was already in the list.
- **Change 1 (realisation gating).** For each edit, reach = median over changed positions of <Δnet, Δprog>/|Δprog|² at MLP-l's output.
  - An edit is *realised* if reach ≥ 0.9. Only realised edits are scored against TOL.
  - Unrealised edits are reported apart as a compiler limit, together with the ungated pooled agreement.
  - A table is rejected only if its realised edits disagree. If no edit is realised, it is accepted and marked "edit check inconclusive".
- **Change 2 (attention candidates).** Consistency and mass of the modal key are measured on answer positions only (the BOS row is never read), and the cutoff is consistency ≥ 0.95 with no mass cutoff. The lossless check and the tests still decide acceptance. On 103 the layer-2 heads have consistency 0.95–0.98 with mode [_,2,1,4,3,6,5,8,7,9] = partner(i), so they now become candidates.
- **Predictions.**
  - 14: MLP0 table+slope accepted (inconclusive edit check).
  - 103: layer-2 partner attention accepted (M5 showed it is lossless).
  - 19n: unchanged.

### M7 v3 results, 14 and 19n (runs/M7/{14,19n}_v3.log)
- **14: 105/105 pass (min 0.954). Accepted:**
  - MLP0 = table[pos, count_a] + slope per count. Edit check inconclusive: 35 edits had an effect, 0 were realised, median reach 0.022.
  - L1H0 and L1H1 attention = always BOS (constant output).
  - Not accepted:
    - L1H3 → BOS fails value 0 0 a (0.0) and qk k 1 3 mlp0 (0.04), so L1H3 really reads its input.
    - L0H0 uniform is not lossless (0.78).
- **19n: 105/105. Accepted:** MLP1 = constant.
  - Newly proposed: L0H0 = hard positional prev (consistency on answer positions now ≥ 0.95). It is lossless (1.0) but fails qk q/k 0 0 wpe (0.81/0.84). This is the same soft-regime problem as the MLP0 table.
- **Prediction for 14 confirmed. 103 is still running.**

**Decision (user, 2026-12-05): margin effects are in scope for now.** A twin must reproduce answer flips caused by narrow clean margins (e.g. 14's query-position test). As a result, table + slope forms are needed wherever a plain table cannot reproduce the margins.

### M7 v4 plan: soft-pointer tables (19n) and layer-1 head/MLP tables (14), 2026-12-05
- **19n: soft pointer.** The new form reads the pointer variable through the head's attention instead of its argmax:
  MLP0 = Σ_v massL0H0(v) · TABLE[tok, v], with rows solved per tok by least squares. There is also a + slope-per-row variant.
  - Under interventions the variable follows the head:
    - value: mass wb on BOS and 1−wb on the set token;
    - swap: the donor's masses;
    - delete: the clean marginal.
  - Target: the qk L0H0 wpe tests (best so far 0.891). These tests change L0H0's soft spread, which an argmax variable cannot see.
- **14: layer 1.**
  - New candidates: head-output tables for layer-1 heads whose attention is not rewritten (L1H2 = TABLE[...]).
  - max_try is raised to 14, so that MLP1 table[cnt0_2] (count of a, 10 rows) gets a turn. Earlier it was never tried.
  - Prediction: the MLP1 tables failed 'value 0 0 a' because they were not keyed on L0H0's count, so keying on cnt0_2 should fix that test.
- Margins are in scope, so slope forms stay.

### M8: self-contained program under the M7 test suite (plan, 2026-12-05)
- **Why.** The M7 twin is the network with some components replaced. Everything else (L0H0 q/k, layer-1 heads, MLP1, the readout, and all dropped paths) still runs on the full network residual stream, so 105/105 shows that the rewrites are safe but not that the program is sufficient. The slope term in particular reads the network's full MLP0 input.
- **What scripts/m8_selfcontained.py does.** It runs ONLY the structure's paths. Each consumer sees its listed paths plus one constant stand-in (the global clean mean of the rest). MLPs are either the network MLP applied to the program's input, or a table + slope built from the program's own clean runs; the slope is the Jacobian at the per-key mean *program* input. The M7 tests are translated into program terms (see the script docstring) and compared with the network's answers. The duplicate lm_head term is dropped on load.
- **Runs on 14 (runs/M4/14_20/structure.json):**
  - (a) MLPs as functions;
  - (b) MLP0 = table[pos, cnt0_2] + slope per count;
  - (c) as (b), with wpe added to MLP0's inputs. A table keyed on pos while MLP0 does not read wpe is structurally dishonest.
- **Prediction.** (a) fails the margin test and some q/k tests. Whether (b) or (c) passes tells us whether the dropped paths matter at the margins.

### M8 result on 14, runs (a), (b), (c) (runs/M8/14/selfcontained_{a,b,c}.json)
- **Score.** All three runs give 101/105 with clean agreement 0.99995. Swap 10/10, delete 10/10, value 11/12, qk 69/72.
- **Failing tests** (the same four in every run):
  - value 0 0 a: 0.0
  - qk q 0 0 wpe: 0.68
  - qk k 0 0 wte: 0.64
  - qk k 1 3 mlp0: 0.036
- **MLP0 is not the limit.** With the program's own input, table + slope reproduces exactly what the MLP-as-function version does.
- **A missing path.** The program gives L1H3 no q/k inputs (a constant), but in the network L1H3's key reads MLP0. When the count moves (value L0H0 := a, or the margin tests), MLP0 moves, and with it the network's L1H3 attention. The M7 twin passed these tests only because L1H3 there read the full network residual.
- **Next.** Runs (d)–(f) add mlp-0 → L1H3 k (and q).

### M8-E: edits applied to the network as activation interventions (plan, 2026-12-05)
- **Decision (user, 2026-12-05).** Program edits are tested by applying the matching change to the network's activations, the same way interventions are applied. Nothing is compiled into weights.
  - "Network weights can implement the edit" is a separate, optional claim. It is no longer part of "editable like code".
  - The realisation / reach problem (M7-14c) disappears, because the change is applied directly at the component.
- **Table-row edit** k := k', where k and k' differ only in the edited variable (e.g. same pos, count 3 := 4).
  - Program side: row_k := row_k', and slope J_k := J_k'. x̄_k is kept.
  - Network side: wherever the network's key is k, MLP-l runs on its input shifted by x̄net_k' − x̄net_k. The program form row_k' + J_k'(x − x̄_k) is the first-order expansion of this shifted MLP.
  - Score: agreement on the positions whose program answer changes (TOL 0.9 per edit), the pooled value, and overall agreement.
- **Attention-pattern edits** (set the head's pattern to the program's pattern) come next.

### M8 diagnosis on 14 (DIAG=1, runs (d)/(g)) and the M8-R plan, 2026-12-06
- **Adding mlp-0 to L1H3's key changed nothing (d).** The diagnosis shows why:
  - qk k 1 3 mlp0: in BOTH network and program, L1H3 leaves BOS (0.97 → 0.00 / 0.10). The network's answers then change heavily (65% → 0); the program's do not, because its only L1H3 value path is attn_output-0-2-wte. **L1H3 is dormant**: on clean inputs it sits on BOS, so its value paths are inert there and were folded away; off-distribution it reads them.
  - value 0 0 a: the network's L1H2 leaves BOS completely (0.94 → 0.00, answer 9). The program's L1H2 has no q input, so it stays at 1.00 and answers 8.
- **(g)** = q1.2 + q1.3 + k1.3 from mlp-0 → 100/105. This breaks delete head 1 2 and fixes nothing.
- **(h)/(i)** = L1H3 value paths into lm_head, ± q1.2:mlp-0 (running).
- **Plan M8-R (scripts/m8_repair.py).** Greedy single-path additions on the self-contained program, scored on the full M7 suite and never breaking a passing test, as M4 but on the self-contained program and the new tests. Candidates (145 for 14): every source into every head's q/k, the MLP inputs, and the readout, including value paths through layer-1 heads.

### M7 v4 results (runs/M7/{14,19n}_v4.log), 2026-12-06
- **14: 105/105** (min 0.954).
  - Accepted: MLP0 table+slope (edit check inconclusive, as in v3), plus L1H0/L1H1 → BOS. Nothing new in layer 1.
  - L1H2 output = TABLE[count_a] fails only qk q 0 0 wpe (0.858, the margin test).
  - L1H3 output tables fail value L0H0 := a and the margin tests: L1H3 is dormant on clean inputs (see M8).
  - MLP1 table[cnt0_2] was still not reached within 14 tries: many other 10-row sets come before it.
- **19n: 105/105** (min 0.953).
  - Accepted: L1H0 output = constant, **L1H2 output = TABLE[tok, ptr0]** (10 rows), L1H3 output = constant.
  - MLP1 = constant is no longer accepted once L1H2 is a table: it fails delete L0H0 0.879 and qk q 0 0 wpe. The greedy order matters.
  - MLP0, soft-pointer table (Σ_v attn(v)·TABLE[tok, v]): fails only qk q 0 0 wpe (0.884; best plain/slope form fails one test at 0.891).
  - Soft + slope is not lossless (0.59), probably because a Taylor term keyed on the hard key is wrong for soft rows. Fix pending.

### M7 v3 result on 103 (runs/M7/103_v3.log), 2026-12-06
- **243/243 pass** (min 0.910, per-sequence min 0.398).
- **Accepted:** all four layer-2 heads = hard positional partner(i) [_, 2, 1, 4, 3, 6, 5, 8, 7, 9] (consistency 0.996–1.000).
- **No MLP table accepted.** Every MLP0/1/2 form fails only delete head 2 0 (0.63–0.81).
- **Caveat.** M5 found that partner fails delete MLP0/MLP1, but here those tests pass at 1.0. The M7 delete uses the per-POSITION mean. MLP0/MLP1 are position tables on clean inputs, so their per-position mean equals their clean output, and the deletion removes nothing. The delete test is therefore blind to position-coded components. See reviewer question.

### M7 v5 / M8 plan: global-mean deletion added to the suite (user decision 2026-12-06, option (a) of the reviewer question)
- **New test type:** gdelete <component>. The component's output is replaced by its mean over inputs AND positions; deleted layer-0 variables are marginalised as before. Per-position `delete` stays. Test counts: 14 and 19n 115 (from 105), 103 258 (from 243).
- **In M8** (self-contained), the paths through a deleted head take their global path means, and a deleted MLP its global mean output.
- **Predictions:**
  - 103: partner(i) as a pure function of position fails gdelete mlp 0 / mlp 1. M5 saw answer changes of 58.8% / 25.3% when the position code is removed.
  - 14 / 19n: little change. Their MLPs are not position-only.
- **Reruns:** M7 on all three (tag _v5), then the M8 repair on 14 (singles + pairs).

### M9: multi-intervention suite (plan, 2026-12-06): interventions applied together, reported by size with Clopper-Pearson bounds
- **Why.** Since M7, every test has been a single intervention. The standing instruction asks for results grouped by intervention size with Clopper-Pearson bounds, which E016-A/A2 did for the older head-level programs. That has not been carried over.
- **Atoms:**
  - swap / delete / gdelete of every component;
  - value settings of layer-0 heads;
  - q/k source replacements.
- **Sets.** At most one atom per target (a component's output, or one side of one head's q/k).
  - Size 1 = all single tests.
  - Size 2 = all pairs of swap/delete/gdelete atoms on distinct components (405 for 14 and 19n).
  - Size k = 3..#components: 200 random sets each (targets without replacement, one random atom each).
- **Reported per k:** mean and minimum per-position agreement, the share of sets ≥ 0.9 with a 99% Clopper-Pearson lower bound, and the 5 worst sets.
- **Proposed gate:** every size k has a CP99 lower bound ≥ 0.95. With 200 sets this needs at least 197/200 passing; with all 200 passing the bound is 0.977.
- **Code:**
  - m7 `run` and m8 `prun` / `comp` accept ('multi', [atoms]); single interventions behave as before.
  - `m7.multi_sets` and `multi_suite`; `m7 --replay admissible.json` rebuilds accepted rewrites without the greedy search; `--multi 1` on m7 and m8.
- **Fixed bug.** In m8, a gdelete'd head's global path mean ([1,1,d]) did not broadcast inside later heads. The first M8-R relaunch crashed on its first evaluation; it has been restarted.
- **Smoke tests** (n_random = 5, 200 inputs):
  - M7 twin of 14 (v4 rewrites): singles 114/115. **gdelete head 0 0 = 0.0**: marginalising the deleted count over its clean distribution is not what MLP0 does with the global-mean L0H0 output. Pairs 384/405.
  - Self-contained 14 program: singles 109/115, pairs 358/405 (mean 0.886).
- **Full runs** (n_random 200, 1000 inputs) start after the v5 runs and M8-R finish.

**M9 gate (user decision, 2026-12-06).**
- **Sizes 1 and 2:** CP99 lower bound ≥ 0.95.
- **Sizes ≥ 3:** no fixed bar. The pass share must not drop arbitrarily or steeply as k grows.
  - Operational check: the pass share at k must not fall more than 0.05 below the share at k−1.
  - Any drop must be explained by the worst sets (e.g. a specific component combination), not be spread across sets.

## GOAL (user, 2026-12-06)
Build the closest possible abstract causal model of each network: a **self-contained D-RASP program**, with minimal extraneous parts, that models how the network actually computes and stands up to interventions **at the granularity of its variables** (approximate causal abstraction, Geiger et al.). Gate: CP99 lower bound ≥ 0.95 at intervention sizes 1–2, and no steep drop beyond. All work below is organised around this; see reviewer question "Is the twin a causal abstraction?" for the four formal pieces (τ, ω, intermediate agreement, scope).

### M10: variable alignment and decode-based intervention semantics (plan, 2026-12-06), goal items 2 and 3
- **Alignment (τ) for layer-0 head variables.** Head h's token path is y = A @ (W_E[tok] W_V W_O) = Σ_v s_v u_h(v), with u_h(v) = W_E[v] W_V W_O over v ∈ [BOS] + TOKS. The shares s are the head's variables:
  - count_t = round(s_t / (1 − s_BOS) · (T−1));
  - ptr = argmax_v s_v;
  - ptrw = the shares.
  They live in the ≤ (1 + |TOKS|)-dimensional span of u_h. Decoding is least squares on that basis: exact on clean inputs, and defined for ANY activation.
- **Semantics (ω).** A program variable is always the decoded value of its aligned activation. For every network intervention (swap, delete, gdelete, value, q/k, combinations), the program applies the same operation to its own path, and its variables follow by decoding. This replaces the special-case rules (variable := donor's / := c / marginalised). In particular, deletion now means "the count encoded by the mean activation", not "average the table over counts" (cf. the M9 smoke-test gdelete L0H0 = 0.0).
- **Variable-level tests.** For each decoded head and token t:
  - swap s_t with the donor's;
  - set count_t := c for every c;
  - set s_t to its clean global mean.
  In each case the BOS share is kept and the other token shares are rescaled to sum to 1; the result is re-encoded and applied to that subspace ONLY. The same operation is applied to the network's and the program's token path.
- **Code.**
  - m7: `decode`, `var_op`, `decoded_vars`, `var_tests`; run records ("ywte", 0, h) and accepts ("var", h, kind, ti, arg); means_for gives smean.
  - m8: `--decode 1`, `--var_tests 1`.
  - Both are staged behind flags while M8-R runs, so its test semantics stay fixed.
- **First check.** Decoded vs attention-based variables on clean inputs, all three models (cond(U), agreement per count).

**GOAL addendum (user, 2026-12-06): editable like code.** Modifying the program must give results similar to the corresponding set of interventions on the real network. Edits and interventions use the same machinery:
- an intervention sets a variable to a constant or a donor's value;
- an edit sets it to a FUNCTION of the program's variables.

Every edit family needs a network counterpart through the alignment:
- (a) variable maps, e.g. count_a := f(count_a, ...): per-input var_op "set", decode → f → re-encode;
- (b) table rows: MLP input shift by x̄net_k' − x̄net_k (M8-E);
- (c) attention rules: impose the edited pattern;
- (d) wiring, i.e. a consumer reads a different variable: re-encode that variable into the consumer's input path.

Edits are reported like interventions (by family, and by the number of edits combined), under the same CP99 gate.
**M10 first check: the share basis is rank-deficient (2026-12-06).**
- Decoding all token shares by least squares fails on 14 and 103: cond(U) ≈ 1e8, decoded counts agree 0–78%. 19n is fine: cond 6–34, and only the BOS row differs.
- Cause: u_h(v) spans at most d_head dimensions.
  - **14** (d_head = 2): in L0H0, u(BOS), u(b), u(c) are collinear and u(a) is exactly opposite (cos −1). L0H0 carries essentially ONE number, "a versus the rest". count_b and count_c are not in the head.
  - **103** (d_head = 6): 12 token vectors in 6 dimensions.
- **Revised alignment:** z = y Q_h on the head's actual subspace.
  - Counts are decoded by a linear readout fitted on clean data; pointers by nearest class mean.
  - A variable counts as aligned only if its decoder is ≥ 0.99 accurate on clean inputs.
  - Interventions move z along the decoder direction only (1-d, DAS-style).
- **Note on the user's question (intervention-trained sparse dictionaries for MLPs that do not table well):**
  - Proposal: a transcoder trained on MLP inputs collected under the whole intervention suite, with an end-to-end logit loss on the self-contained program.
  - Table indicators and slopes act as fixed latents; free sparse latents explain the residual.
  - Train on part of the suite, judge on held-out intervention types and sizes.
  - Network counterpart of a latent edit: Δdecoder × encoder(network MLP input), added to the MLP output.
  - First target: 103's MLP2. Awaiting the user's go.

### M10 alignment map on clean inputs (staged decoders, 2026-12-06)
Aligned variables (decoder ≥ 0.99):
- **14:** L0H0 count_a (1.000) and ptr0; L0H2 all counts and ptr2 (1.000); L0H3 count_a (0.9998). count_b and count_c are NOT in L0H0 or L0H3.
- **19n:** L0H0 ptr0 = previous token (1.000). No head carries counts.
- **103:** none. L0H0's ptr is 0.926. 103's program variables are position codes (MLP0/MLP1) and partner(i); they need a position alignment, not token shares.

### M11: intervention-trained transcoder for 103 MLP2 (plan, 2026-12-06; user go)
- **Form** (scripts/m11_transcoder.py): y = ȳ + J(x − x̄) + W_dec·TopK(ReLU(W_enc(x − x̄) + b)). ȳ, x̄ and J are fixed (the constant + slope baseline); the sparse latents model the residual.
- **Data:** (MLP2 input, MLP2 output, network answer) from the NETWORK under the TRAIN split, on 150 inputs × 10 positions per intervention. The train split is:
  - clean;
  - swap, per-position delete, value and q/k singles;
  - even-indexed pairs.
- **Loss:** normalised output MSE + 0.1 · CE against the network's answers. MLP2 is the last layer, so the readout is exact.
- **Held out:** gdelete singles, odd-indexed pairs, and all random sets of size ≥ 3.
- **Judged** inside the twin on the full single suite and the multi suite, reported by split.
- **Readability:** per latent, firing frequency (overall and by position) and the answers its decoder pushes.
- **Runs:**
  - (a) baseline only, ȳ + J(x − x̄);
  - (b) 32 latents, k = 2;
  - (c) 64 latents, k = 4.
- **Prediction.** The baseline fails delete L2H0 (as every table did). The transcoders pass it, since it is in the train split; the held-out results show whether this generalises.

### M7 v5 results with gdelete, 14 and 19n (runs/M7/{14,19n}_v5.log), 2026-12-06
- **14: 115/115** (min 0.900).
  - Accepted: MLP0 = table[pos, count_a] + slope **per row**, plus L1H0/L1H1 → BOS.
  - Slope per count (accepted in v3/v4) now fails gdelete head 0 0 (0.0). A per-row Jacobian is needed because the global-mean L0H0 output lies far from any clean count operating point.
  - Every layer-1 table fails gdelete head 0 0 and gdelete mlp 0 (0.0).
- **19n: 115/115** (min 0.937).
  - Accepted: L1H0 output, L1H3 output and MLP1 all constant.
  - **L1H2 = TABLE[tok, prev] (accepted in v4) is now rejected:** gdelete mlp 0 0.472. Removing MLP0's position information changes what L1H2 does, and a table keyed on tok/prev cannot see that.
- **Takeaway.** Global-mean deletion is the strictest test so far. It removes several v4 readable forms, and it is exactly the off-distribution regime the M11 transcoder is trained for.

## M11-S plan: transcoder mini-sweep on 103 MLP2 + L2H0 diagnosis (2026-12-06)
**Correction.** The single test every replacement fails on 103 is `delete head 2 0` = **L2H0** (fetch head of the swap
task), not L0H0 (reported wrongly in chat).
**Harness** (`scripts/m11_sweep.py`). MLP2 is the last layer and only it is replaced, so the twin's answer under any
intervention set is argmax((x + f(x)) W_U + b_U), x = network MLP2 input under that set. Cache x + network answers once
(train: 150 inputs; eval: 300 inputs; groups train singles/pairs, held gdelete singles, held pairs, 40 random sets per
k = 3..15, extra random pool for coverage), then score any f in seconds. Fixes vs M11: regression target = true mlp(x)
(M11 used the overwritten component for MLP2-ablation sets); CE only where the answer depends on mlp(x).
**Questions / configs.** (1) CE weight lam 0 / 0.1 / 1 / 10, hinge-margin loss. (2) Sparsity frontier n x k.
(3) Training coverage: clean only / current / + extra random sets / oracle (includes held-out types: upper bound).
(4) Skip term on/off, BatchTopK, AuxK, 4x steps. (5) Neuron-basis top-k of the real MLP (readability baseline) and
exact MLP (harness sanity check = 1.0 everywhere).
**L2H0 diagnosis.** Under delete L2H0: network accuracy, logit-margin distribution of the network answers, and whether
the exact-MLP readout is near the decision boundary (margin effect) vs a systematic shift.
Expectation: delete-L2H0 failure is a margin effect (broken network, near-tied logits); CE/margin weight helps it,
coverage helps held-out types, sparsity costs little down to k=2.

## M11-S results (2026-12-06) — `runs/M11/103/sw_*.json`, logs `runs/M11/sw_*.log`
Harness check: exact MLP = 1.000 everywhere (min 0.998, fp16 cache); fixed baseline reproduces the full M11 run.
**L2H0 diagnosis** (`delete head 2 0` = L2H0, the swap task's fetch head: q pos 1->2, 2->1, 3->4, ... at mass 1.0).
Deleting it breaks the network (agrees with its clean answer on 47%); its remaining answers are near-ties: logit margin
median 1.8 (clean 29), 32% < 1; MLP2 decides the answer on ~60% of rows. L0H0 = near-self head, deletion harmless
(margins >= 16). **Every failing set in the sweep contains an L2H0 deletion** (42/472 held pairs = exactly the failures
of all non-oversampled configs); all other pairs pass for every transcoder. Worst case `delete L2H0 + swap MLP2`: MLP2
sees a clean donor input that every transcoder fits (fvu 0.03) and still flips 23% — a pure precision demand (needs
logit error below ~0.3 on nearly all rows).

| config | clean fvu | L0 | singles tr/held | held pairs pass / CP99 / min | random k3-15 pooled pass / CP99 |
|---|---|---|---|---|---|
| baseline (ybar + J dx) | 0.440 | - | 0.996 / 0.933 | 0.898 / 0.861 / 0.60 | 0.738 / 0.691 |
| real MLP, top-16 of 96 neurons | 0.277 | 16 | 0.996 / 0.933 | 0.896 / 0.859 / 0.52 | 0.702 / 0.653 |
| n32 k2 (ref) | 0.035 | 2 | 0.996 / 0.933 | 0.909 / 0.873 / 0.78 | 0.812 / 0.768 |
| n32 k1 | 0.050 | 1 | 0.996 / 0.933 | 0.909 / 0.873 / 0.78 | 0.806 / 0.762 |
| n64 k8 | 0.020 | 8 | 0.996 / 0.933 | 0.924 / 0.891 / 0.86 | 0.871 / 0.833 |
| n256 k4 | 0.021 | 4 | 1.000 / 1.000 | 0.922 / 0.888 / 0.82 | 0.862 / 0.823 |
| n32 k2 clean-only training | 0.030 | 2 | 0.996 / 0.933 | 0.905 / 0.869 / 0.61 | 0.787 / 0.742 |
| n32 k2 no skip | 0.070 | 2 | 0.996 / 0.933 | 0.907 / 0.871 / 0.65 | 0.756 / 0.709 |
| focus (L2H0 sets x10, lam 10) n256 k8 | 0.045 | 8 | 1.000 / 1.000 | 0.945 / 0.915 / 0.76 | 0.846 / 0.806 |
| exact MLP | 0 | - | 1 / 1 | 1.000 / 0.990 / 1.00 | 1.000 / 0.991 |

Little / no effect: CE weight 0-10, hinge margin loss (hurts when large), BatchTopK (worse), AuxK, 4x steps, extra random
coverage, even oracle training on held-out types. Matters: skip term (on), intervention training vs clean-only (worst
case 0.61 -> 0.80), active latents k and dictionary size. Oversampling the L2H0 regime passes all singles and lifts held
pairs to 0.945, but costs clean fit and random-set accuracy (capacity spent on the broken regime).
**Conclusions.** (1) No sparse replacement reaches the gate (pairs CP99 >= 0.95); best 0.915. (2) The binding constraint
is one regime: predicting a broken network's near-tie guesses. (3) Sparsity is cheap away from that regime (k=1 ~ k=2);
the margin bar pushes toward many active latents, i.e. against readability. (4) The real MLP is not sparse in its neuron
basis. (5) Decline with k is gradual and tracks P(set contains an L2H0 deletion), not an arbitrary cliff.
Caveats: train inputs (X[:150]) are a subset of eval inputs (X[:300]); 40 random sets per k.
Literature (agent search): no prior work found that trains SAEs/transcoders on intervention-generated data or judges them
on held-out intervention types; closest: e2e SAEs (Braun 2024, KL), skip transcoders (Paulo 2025), Jacobian SAEs
(Farnik 2025), SPD (Bushnaq 2025, stochastic ablation training), InterpBench SIIT (Gupta 2024), Makelov 2024 / MIB
(evaluation under intervention), MOLT / Mixture of Decoders (piecewise-linear MLP replacements).

## M12 plan: automatic fragility profile (2026-12-06)
**Why.** L2H0-type failures were found by hand: the checker rejects every rewrite that fails a test but never asks
whether the test itself is a near-tie regime that no approximation can match. That is a property of the network alone.
**What.** `scripts/m12_fragility.py <model>`: for every single test and every swap/delete/gdelete pair, the network's
top-1 vs top-2 logit margin per answer row; fragile = >= 5% of rows below 10% of the clean median margin. Precision
budget = (1 - TOL) margin quantile (a replacement's logit error must stay below it). Attribution = share of each
component's pairs that are fragile. Models 14, 19n, 103 (300 inputs).
**Expectation.** 103: delete / gdelete L2H0 fragile, attributed to L2H0. Check whether 14's and 19n's stubborn failures
(14: gdelete L0H0, value L0H0, qk L0H0; 19n: gdelete MLP0) are fragile regimes too.

## M12 results (2026-12-06) — `runs/M12/fragility_<model>.json`, 7–46 s per model
Fragile = >= 5% of answer rows with margin < 10% of clean median. Budget = logit error a rewrite may not exceed.

| model | clean median margin | fragile singles (budget, net agrees w/ clean) | fragile pairs | top components |
|---|---|---|---|---|
| 14 | 92.4 | qk q L0H0 wpe (4.2, 0.73), qk k L0H0 wte (2.4, 0.53), qk q L0H0 wte, qk k L0H0 wpe | 1.7% | L1H3, L0H0, MLP0 |
| 19n | 58.3 | gdelete MLP0 (2.8; 99.95% near-tie, 0.59), gdelete L0H0 (3.2, 0.78) | 15.6% | L0H0, MLP0 |
| 103 | 29.1 | delete L2H0 (0.28, 0.47), gdelete L2H0 (0.41, 0.45), gdelete MLP0 (2.9), gdelete MLP1 (4.7) | 18.8% | L2H0 (67% of its pairs), MLP0, MLP1 |

**It recovers every hand-found case without any rewrite:** 103 L2H0 (budget 0.28 = the hand estimate ~0.3), 103
gdelete MLP0/MLP1 (the tests rejecting 103's MLP0/MLP1 tables in v5), 19n gdelete MLP0 (rejected the L1H2 table at
0.472), 14's qk L0H0 failures in the self-contained program (0.68 / 0.64). It also separates them from STRUCTURAL
failures: 14's gdelete L0H0 and value L0H0 (score 0.0) and 19n's MLP0 qk q L0H0 wpe failure are not fragile -> real
errors in the program, to be fixed structurally.
**Next (compiler integration).** (1) Run M12 first; tag every test fragile / robust with its budget. (2) The checker
reports failures in two classes; for fragile ones it measures the candidate's logit error against the budget on the
fragile rows (precise reason, and cheaper). (3) Policy: a rewrite that fails only fragile tests is a precision problem
-> keep the readable form for the robust regime and use the intervention-trained transcoder (M11-S, kept as the backup)
or the exact component there; a rewrite that fails robust tests is wrong -> reject. Gate unchanged (margins required).

## M12-W: fragility wired into the checker + full repass (2026-12-06)
**Correction.** The 103 v5 run had not died: it finished at 20:14 (258/258, min 0.942; accepts only hard positional
attention for L2H1 and L2H2, every MLP table rejected). The process check missed it (grep "python" vs "Python"); the
restart was a duplicate and was stopped.
**Wiring** (`m7_admissible.py`, shared by `m8_selfcontained.py`). Acceptance rule UNCHANGED (all tests >= TOL, margins
required). Added: network margins for every test at start-up (NET_MARGIN), near-tie eps = 0.1 x clean median margin,
FRAG per test (near-tie share, budget = (1 - TOL) margin quantile, fragile if share >= 5%). Every failure is labelled:
precision = robust (non-tie) rows agree >= 0.98, disagreement in near-ties; structural = otherwise. Verdicts read
"rejected: n tests fail (s structural, p precision)". Multi suite per size k: robust sets / fragile sets
(n, pass, CP99), failure classes, and share of sets with no structural failure (CP99).
**Repass** (n_random 200, 1000 multi inputs): M7 twins (replay) 14_v5, 19n_v5, 103_v5; M8 self-contained 14
(14_20 structure, no tables/adds = 109/115 start of repair) and 103 (M4 structure, first M8 run on 103). 19n has no M4
structure -> twin only. Expectation: most failures of 14/19n twins are structural at pairs; 103's are precision (L2H0).

## M13 plan: localise / diagnose / repair structural failures (2026-12-06)
`scripts/m13_repair.py <model> <admissible.json>` on M7 twins (M8 path-divergence localisation = next step).
Collect structural failures (singles + all swap/delete/gdelete pairs, 500 inputs for pairs); localise by reverting one
rewrite at a time (pairs of rewrites if no single reversion fixes = coupled errors); diagnose the main culprit on its
failing sets: off-range (NN distance of its input to clean inputs > 3x clean NN distance), missing input (a variable
not in the key explains >= 50% of the within-key residual), attention moves (network mass on the rule's positions drops
> 0.1 vs clean), linearisation (dropping the slope term raises agreement > 0.05). Repair candidates by diagnosis:
interpolated count read, plain table, other slope variants, key + missing variable, revert (exact component). Accept the
most readable candidate that keeps all singles passing, does not lower pair passes, and fixes >= 1 target. Bar unchanged.
Taxonomy of other failure forms to add later (chat 2026-12-06): constant stand-in that should vary, discretisation
(integer count / argmax pointer vs continuous), missing interaction, coupled compensating errors, greedy lock-in,
alignment failure (variable not carried where mapped), wrong intervention translation (omega bug), sampling at TOL.
First case: 14 v5 twin (MLP0 table[pos, cnt0_2] + slope per row; L1H0/L1H1 -> BOS).

## M12-W results: full repass with fragility labels (2026-12-06)
`runs/M7/<m>_v5frag/multi.json`, `runs/M8/<m>/selfcontained_frag.json`, logs `runs/M7/*_v5frag.log`, `runs/M8/*_frag.log`.

| model | singles | pairs pass / CP99 | pair fails struct / prec | robust sets CP99, k=3..max | notes |
|---|---|---|---|---|---|
| 14 twin (v5) | 115/115 | 388/405 / 0.929 | 14 / 3 | 0.927-0.963 | fails = gdelete L0H0 + another head |
| 19n twin (v5) | 115/115 | 358/405 / 0.842 | 45 / 2 | 0.80-0.95 | |
| 103 twin (v5) | 258/258 | 936/945 / **0.980** | 8 / 1 | 0.926-0.973 | attention-only twin: passes gate |
| 14 self-contained | 109/115 | 358/405 / 0.842 | 45 / 2 | 0.63-0.81 | 6 single fails all structural |
| 103 self-contained | 240/258 | 669/945 / 0.672 | 276 / 0 | 0.65-0.88 | dropped L0H0 length head, MLP0/1, L2H0 delete (0.22) |

**Main finding: failures are overwhelmingly structural, not margin effects.** The network-only profile flagged 14's
qk L0H0 tests as near-tie regimes, but the self-contained program also fails their robust rows (0.955 / 0.67) ->
structural; the per-row label is what separates them. Fragile sets are passed well by the 103 twin (171/180 pairs).

## M13 results, 14 v5 twin (`runs/M13/14/repair.json`, 75 s)
Start: singles 114/115 (gdelete L0H0 at 0.894, borderline at TOL on this sample), pairs 387/405, CP99 0.926, 15
structural + 3 precision. Localisation: all 16 structural sets -> MLP0 table[pos, cnt0_2] + slope per row; none coupled.
Diagnosis: **off-range** (MLP0 input under gdelete L0H0 is ~550x the clean NN distance from any clean input; error
~3e4 x clean). "missing input tok" was an artefact of the huge off-range error -> diagnosis now reports missing input
only when in range. Repair: no readable form passes (interp count read, plain, slope per cnt, key + tok all fix 0/16;
slope per pos fixes 14/16 and pairs 400/405 but breaks one single). REVERT (exact MLP0): singles 115/115, pairs
402/405, **CP99 0.975 -> passes the gate**, at the cost of MLP0 readability. Open: a readable form for MLP0 that is
right off-range (MLP0's response to the average L0H0 output is not any count's row nor linear around one).

## M13 results, 19n and 103 twins (`runs/M13/{19n,103}/repair.json`)
**Localisation/diagnosis worked; repair degenerated.** 19n: culprits = the three constants (MLP1 25 sets, L1H0 15,
L1H3 4; 11 coupled = pairs of constants). MLP1 off-range (NN ratio 14-27 under L0H0 deletions). 103: culprits = the two
hard positional rules, **attention moves**: under gdelete MLP0 L2H1's mass on its rule drops 0.96 -> 0.33 (L2H2 0.95
-> 0.25) -> the swap pattern reads a position code written by MLP0, not raw position. Repair: the only candidate for
constants / attention rules was REVERT, taken every round, until the twin = the network (19n pairs 0.845 -> 0.989,
103 0.979 -> 0.995). Same as 14's MLP0. **These "repairs" are not results.**
**Fix (next).** (1) Revert = last resort, reported as unrepaired, never chosen while a readable candidate exists, and
counted against readability. (2) Candidates: constants -> local missing-input test for head outputs, then keyed tables;
attention moves -> keep the rule but read its variable through the carrying component (103: partner(position code from
MLP0)), so deleting the carrier degrades the rule as in the network.

## M14 plan: unpruned self-contained program as the upper bound (2026-12-06)
**Direction (user, 2026-12-06).** One object only: the RASP / self-contained program. The M7 twin is retired as a
result (diagnostic at most). Repair = add pruned program parts back; minimality = prune only while tests pass.
**Check.** `scripts/m14_full_structure.py` writes the unpruned structure (every path into every consumer). With every
path listed, stand-ins hold only constants, so the program equals the network. Run it through the full suite
(`m8_selfcontained.py --multi 1`) on 14 and 103. Expectation: everything passes (clean = 1.0). Any failure = a
program-side intervention translation bug (omega), to fix before pruning / repair. Then: prune from full under the full
suite (singles + pairs, CP99 gate) -> minimal program; compare with the current pruned programs (14: 20 paths, 103: M4).

## M14 results, 14 (2026-12-06) — `runs/M14/14/structure_min.json`, log `runs/M14/14_prune.log`
**Unpruned program = network:** 115/115 at exactly 1.0 (clean 1.0), pairs 405/405 -> program-side interventions are
translated correctly; every earlier failure of the self-contained programs came from pruning.
**Pruner** (`scripts/m14_prune.py`; m8 made importable: derive / standins / set_structure, path-value cache).
Components: L1H0, L1H1, L0H1 removable (pair failures 6 -> 8 -> 10 = the budget for CP99 >= 0.95 with 405 pairs);
L0H0 and MLP0 needed for clean; **L1H2, L1H3, MLP1 needed: without any one, gdelete L0H0 = 0.0 (structural)** — the
backup route the clean-relevance pruning (V1/M2) had dropped, and the cause of the old program's failures; L0H2, L0H3
needed at component level only for qk q L0H0 wpe (precision class). Then path entries: 111 -> 21 in two passes (1007 s).
**Minimal program (21 entries; heads L0H0, L0H2, L1H2, L1H3; MLP0, MLP1):** singles **115/115**, pairs **397/405,
CP99 0.9575 -> first self-contained program passing the gate.** Structure: L0H0 q/k/v <- wte, wpe; L0H2 q <- wte, wpe,
k/v <- wte; MLP0 <- L0H0(wte, wpe), L0H2(wte); L1H2 q <- mlp-0, k <- L0H0-wpe, v <- mlp-0; L1H3 k <- L0H0-wpe, mlp-0
(q = stand-in), v <- mlp-0; MLP1 <- mlp-0, L1H2-mlp-0, L1H3-mlp-0; readout <- mlp-0, L1H2-mlp-0, L1H3-mlp-0, mlp-1.
Remaining 8 pair failures: (gdelete L0H0 or gdelete MLP0) x (L1H2 / L1H3 intervention); 6 structural, 2 precision.
Caveats: MLPs are still exact network MLPs (wiring minimal, MLPs not yet readable); greedy order spent the pair budget
on the first three component removals (order dependence untested); random sets k >= 3 running (`14_min_multi.log`).
103: first attempt too slow (1178 entries, no sub-path sharing) -> path-value cache added, restarted.

## MLP-T plan pointer (2026-12-06)
New sub-project `experiments/mlp_transcoder/` (user, 2026-12-06): first a full dossier of one MLP under all
intervention types (14 MLP0), then tiny intervention-training transcoder experiments that compose into a training
algorithm. Plan in `experiments/mlp_transcoder/PLAN.md`; not started. M14 pruning continues in parallel (103 running).

## MLP-T Stage A results: dossier of 14 MLP0 (2026-12-06) — `experiments/mlp_transcoder/dossier_14_mlp0.md`
- Clean input 1-D (99.8% variance on one direction); interventions stay on that line and inside its range; they land
  BETWEEN clean points (gdelete L0H0 collapses all rows to one interior point). 49 affine pieces on clean; <= 3.4% of
  intervention rows use a new piece.
- Downstream budget: 4.6% of output rms flips 10% of answers on clean; 1.3-1.8% under qk L0H0 tests; minor output
  directions (0.2% of variance) ~10x more sensitive than the dominant one -> plain MSE mis-weights errors.
- Tables fail because they read the count from attention (unchanged by output deletions) and average rows.
- **New readable form: MLP0 = g(t), t = one scalar read from the MLP input, g piecewise linear (31 pieces).** Network
  with only MLP0 replaced: 115/115 singles, 405/405 pairs. Inside the minimal RASP program (M14): singles 113/114
  (qk q L0H0 wpe 0.897, precision), pairs 396/405 CP99 0.9542 (exact MLP0: 114/114, 397/405). Meaning of t not pinned
  down (R2 0.86 with continuous count + position).
- Neurons: one ramp feature copied over 32 neurons (12 carry 90% of output).
- m8: callable MLP replacements accepted in `tabs`. Bug fixed on the way: clean rows repeat, NN spacing = 0.
Next: check the low-dimensional-curve picture on 14 MLP1, 103's MLPs (and Tomita 7) before Stage B1.

## MLP-T A4d plan: name the low-rank input directions (2026-12-06) — `experiments/mlp_transcoder/a4d_named_directions.py`
Question (user): 19n MLP0 passes as a function of 4 input directions (A4b rank 4: 115/115, pairs 396/405, CP99 0.9542).
Are those 4 numbers program variables? Two parts, generic in model / layer / rank:
1. Naming: z = top-r clean input coordinates. Share of the variance of z explained by cell means of discrete program
   variables (tok, pos, ptr0, counts, and joint keys); number of cells; how well separated the cells are (share of
   clean rows whose nearest cell centre is their own cell).
2. Forms, tested in the network with only this MLP replaced (diagnostic, same suite as A4b: all singles + all pairs):
   - snap: z -> nearest cell centre c(z); f = mlp(mu + c V). A table with one row per cell, key read from the input.
   - snap + slope: f = (affine piece of the MLP at the cell centre) applied to mu + P_r (x - mu). One affine map per cell.
   - unlabelled baseline: k-means centres, same number of cells.
Pass = all singles >= TOL and pairs CP99 >= 0.95. Prediction: tok,ptr0 explains most of z; snap alone fails the qk
L0H0 wpe tests (inputs between cells), snap + slope is close to the rank-4 curve.

## MLP-T A4b / A4d results so far: other MLPs, and naming 19n MLP0's directions (2026-12-06)
A4b (curve on top-r clean input directions, network with only that MLP replaced; singles / pairs CP99):
| MLP | clean input rank99 | lowest passing r | at that r | below it |
|---|---|---|---|---|
| 14 MLP0 | 1 | 1 | 115/115, 405/405 (0.9887) | - |
| 14 MLP1 | 2 | 6 | 115/115, 405/405 (0.9887) | r 1-4: 109-110 singles, CP99 0.84-0.86 |
| 19n MLP0 | 11 | 4 | 115/115, 396/405 (0.9542) | r 1-3: clean 0.66-0.85 |
| 19n MLP1 | - | 2 | 115/115, 396/405 (0.9542) | r 1: 115/115, 393/405 (0.9444) |
| 103 MLP0 | 10 | none up to 8 | - | r 8: clean 0.70; r <= 6: clean ~0.3 |
103 MLP1 / MLP2 still running.
A4d, 19n MLP0, r = 4 (`A4d_named_19n_mlp0.json`). Naming: variance of the 4 coordinates explained by cell means:
tok 0.72, ptr0 0.68, pos 0.55, tok+ptr0 0.928 (10 cells), tok+ptr0+pos 0.997 (121 cells); counts <= 0.38 each.
| form | cells | singles | pairs | CP99 |
|---|---|---|---|---|
| snap[tok,ptr0] | 10 | 114/115 | 372/405 | 0.881 |
| snap+slope[tok,ptr0] | 10 | 114/115 | 378/405 | 0.899 |
| snap[tok,ptr0,pos] | 121 | 115/115 | 393/405 | 0.944 |
| snap+slope[tok,ptr0,pos] | 121 | 115/115 | 395/405 | **0.951** |
| snap[kmeans 10] | 10 | 111/115 | 313/405 | 0.721 |
| snap+slope[kmeans 10] | 10 | 114/115 | 376/405 | 0.893 |
- 10-cell forms fail the single `delete head 0 0` (0.854, structural). All pair failures of every form contain
  `delete head 0 0` paired with L0H1 / L0H3 interventions, the same pairs the rank-4 curve fails -> inherited from the
  4-direction truncation, not from the table.
- Labelled cells beat unlabelled k-means at equal size for the plain table (0.881 vs 0.721); with slopes they tie.
- Prediction check: wrong about which test breaks the plain table (predicted qk L0H0 wpe; it is delete L0H0).
- Caveats: key is read from the MLP input by nearest cell centre (own cell is nearest for 94.6% of clean rows at 121
  cells), not from program variables; tested in the network only (no pruned 19n program yet); 0.951 is at the gate.
M14 103: one-at-a-time entry pass too slow (3/1178 in 35 min) -> `m14_prune.py --batch` (bisection), `--n_screen`,
`--pairs_screen` (search on a sample, final check full), `--skip_components`. Restarted; no result yet.

## MLP-T Stage A complete: seven MLPs (2026-12-07) — `experiments/mlp_transcoder/dossier_cross_model.md`
Added since the last entry: 103 MLP1 (rank99 12, 9,316 patterns; curve fails up to r = 8, clean 0.87), 103 MLP2
(rank99 14, 28,820 patterns; r = 1 already gives clean 1.0 and 256/258 singles; only `delete / gdelete head 2 0`
fail, 0.60 at r = 1 -> 0.72 at r = 8; pairs CP99 0.87 -> 0.89, all failures contain an L2H0 deletion).
Three kinds: (1) low-dimensional and passing: 14 MLP0/1, 19n MLP0/1 (1-6 directions); (2) high-dimensional: 103
MLP0/1; (3) easy except in the near-tie regime: 103 MLP2. 14 MLP1 needs directions with no clean variance -> clean
variance is the wrong criterion. Stage B targets: 103 MLP0/1 and 103 MLP2 under L2H0 deletions; 14 / 19n as controls.
M14 103: batched run crashed on a bug in the new screening (donors not cut to the screening inputs); fixed, restarted.
