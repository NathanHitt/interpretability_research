# Literature survey: recurring matrix-level operations in GPT-2 circuits, and candidate D-RASP primitives

Purpose: extend the D-RASP primitive library (Huang et al. 2026, arXiv:2602.08857) with named, minimal, composable primitives. These should be motivated by operations that recur in known GPT-2 small/medium circuits.

Notation. A `select` matrix is M[q_val, k_val] over categorical values. A `project` matrix is P[inp_val, out_tok]. "Effective" QK/OV means the head's weights are composed with W_E (often after MLP0, the "effective embedding") and W_U, giving token×token matrices as in Elhage et al. 2021. **[unsure]** marks things I could not verify against the primary source in this pass. Numbers marked "≈" are recalled from memory and should be re-checked before they are cited.

---

## 1. Mechanism catalogue

### 1.1 Framework: QK/OV circuits, composition, copying eigenvalues
- **Source:** Elhage et al. 2021, "A Mathematical Framework for Transformer Circuits" (transformer-circuits.pub; no arXiv).
- **What it does:** Each head factors into a QK circuit W_E^T W_Q^T W_K W_E (*where* to attend) and an OV circuit W_U W_O W_V W_E (*what* is written). Later heads can read earlier heads' outputs through Q-, K- or V-composition.
- **Matrix form:** A copying OV has mostly positive eigenvalues. The copying score is Σλ/Σ|λ|, and copying heads have a score near 1. Suppression has negative eigenvalues. Composition is measured by ‖W_QK^{h2} W_OV^{h1}‖ relative to a baseline.
- **Cleanliness:** Reported cleanly for attention-only toy models. In GPT-2 small, OV/QK circuits are "approximately" identity plus a large low-rank and noise component.
- **Suggested primitive:** `copy(sign)`, plus a composition rule (K-composition = select on an earlier aggregate). D-RASP already does the latter structurally.

### 1.2 Previous-token heads and induction heads
- **Sources:** Elhage 2021; Olsson et al. 2022, arXiv:2209.11895. GPT-2-small instances from Wang 2022: previous-token heads 2.2, 4.11; induction heads 5.5, 6.9. Other commonly cited induction heads include 5.1, 7.2, 7.10 **[unsure of the full list]**.
- **Previous-token head:** QK is purely positional, attending to k = q−1. OV passes the token identity, writing "the previous token was t" into a subspace.
  - Matrix form: positional QK ≈ shifted identity on positions. OV ≈ an injective map of token embeddings, a relabelling rather than an identity in logit space.
  - Cleanliness: head 4.11 is close to a pure prev-token head (attention mass ≈0.9+ on q−1 **[unsure of number]**).
- **Induction head:** QK matches the current token against the key's *previous* token. This is K-composition with the prev-token head. OV copies the attended token.
  - Matrix form: QK ≈ token-equality I_V evaluated as M[tok_q, prevtok_k]. OV ≈ +I in token→logit space.
  - Fuzzy versions: QK ≈ a block structure over a similarity partition (Olsson: translation and pattern-completion induction).
- **Cleanliness:** Strong. The evidence is prefix-matching and copying scores, co-occurrence with the in-context-learning phase change, and ablations. Kissane et al. 2024 (arXiv:2406.17759) split GPT-2 induction heads into **long-prefix** and **short-prefix** heads (head 5.1 vs 5.5, per their write-up **[unsure which is which]**). So "equality on a longer history" is a real variant.
- **Suggested primitives:**
  - `offset(d)`: exists.
  - `eq` select over (tok, prev-aggregate). This needs no new op if D-RASP's select can take M = I.
  - `copy(+)` project: exists.
  - New: `eq[π]` for fuzzy induction, and an n-gram-key variant (combine of prev and prev-prev) for long-prefix induction.

### 1.3 Indirect Object Identification (IOI)
- **Source:** Wang et al. 2022, arXiv:2211.00593. GPT-2 small, 26 heads in 7 classes.

| Class | Heads | QK (plain words → matrix) | OV (plain words → matrix) |
|---|---|---|---|
| Previous-token | 2.2, 4.11 | Attends q−1 → offset(1) | Moves token identity → injective relabel |
| Duplicate-token | 0.1, 3.0 (0.10) | Attends to an earlier copy of the current token → M = I on tokens, excluding self | Writes "this token is duplicated" (and its position) → existence flag / pointer |
| Induction | 5.5, 6.9 | tok_q == prevtok_k → I via K-comp | Same signal as duplicate heads |
| S-inhibition | 7.3, 7.9, 8.6, 8.10 | From END, attends to S2 (the duplicated name) → rank-one: q ∈ {END-like} × k has dup-flag | Writes a signal that *removes* S from name movers' attention. Contains both token and position signals; Wang report the **position** signal as more important **[re-check]** |
| Name mover | 9.9, 9.6, 10.0 | From END, attends to names not inhibited → rank-one "q is END, k ∈ Names" minus I[q.inhib_tok, k.tok] | Copies the attended name → OV ≈ +I on names. Copy score >95% of names in top-5 (vs <20% for an average head) |
| Negative name mover | 10.7, 11.10 | Same as name mover | OV ≈ −I on names (≈98% negative copy score) |
| Backup name mover | 10.10, 10.6, 10.2, 10.1, 11.2, 9.7, 9.0, 11.9 | Same as name mover, active only when NMs are ablated | +I |

- **Cleanliness:** The circuit reaches ≈87% faithfulness (logit difference) and passes completeness/minimality checks that are only partly satisfied.
- **Merullo et al. 2024 (arXiv:2406.09519)** shows the inhibition→mover channel is a **low-rank subspace**. In GPT-2, a ~3-dimensional subspace indexes list items by *position*, and some head-to-head interactions can be predicted from weight SVDs. So "S-inhibition" is better read as "*positional pointer* to the duplicated item" than as token identity.
- **Kissane 2024** finds causally meaningful intermediate variables in IOI with attention-output SAEs, supporting a "variable-level" program reading.
- **Suggested primitives:**
  - `cls(A,B)`: a class-gated rank-one select (q ∈ END-like, k ∈ Names).
  - `eq` with sign −1, for inhibition.
  - `copy(±)` restricted to a token set S.
  - `exists`/`dup` flag. This is the existing MLP `threshold(exists)`, but a select-level `dup` (eq excluding self → aggregate of a constant) is worth naming.
  - A *pointer* variable (position of a dup) with `eq` on positions.

### 1.4 Greater-than
- **Source:** Hanna, Liu & Variengien 2023, arXiv:2305.00586. GPT-2 small; prompts like "from the year 1732 to the year 17".
- **Attention:** Heads in layers 5–9 (≈5.1, 5.5, 6.1, 6.9, 7.10, 8.8, 8.11, 9.1 **[unsure exact list]**) attend from the final position to the YY token.
  - QK: "q is the second-year slot, k is a 2-digit year token" = rank-one class gate.
  - OV: moves the YY identity, a relabel. No direct copy is useful, since copying YY would be wrong.
- **MLP:** MLPs 8–11 map the YY identity to logits that up-weight all YY' > YY and down-weight YY' ≤ YY.
  - Matrix form: P[yy, out] ≈ upper-triangular indicator on the 00..99 ordering, with a soft boundary. Several neurons each contribute partial, overlapping thresholds. It is "complex but general" and not a single clean comparator.
- **Cleanliness:** Moderate. The circuit recovers most of the probability-difference metric (model ≈82% PD, circuit ≈73% **[re-check]**). The logit-lens/projection plots show a clear upper-triangular pattern, but with leakage near the diagonal.
- **Tigges et al. 2024 (arXiv:2407.10827)** find the IOI and greater-than circuits (and their head roles) persist across Pythia training and scale, so these motifs are not GPT-2 quirks.
- **Suggested primitive:** `order(op, O)` on project: P[x, y] = 1[y op x] over a declared ordering O of a token class. The existing "binned difference" is an MLP op over two variables. This one is a variable→output-token comparison matrix.

### 1.5 Docstring
- **Source:** Heimersheim & Janiak 2023, "A circuit for Python docstrings in a 4-layer attention-only transformer" (Alignment Forum; no arXiv). **Not GPT-2.** It uses a 4-layer attention-only model (attn-only-4l).
- **What it does:** It predicts the next `:param NAME` from the function signature. Mover heads (3.0, 3.6) attend from the docstring position to the *argument that follows* the previously documented argument. Earlier heads (≈0.5, 1.4, 2.0 **[unsure of roles]**) build a "previous argument name" key by positional offset among comma-separated args.
- **Matrix form:**
  - QK ≈ equality between the last documented argument (query aggregate) and the key's previous-argument aggregate. This is induction where the "previous" relation is defined on a *class-filtered* sequence (arguments only), not raw positions.
  - OV ≈ +I copy.
- **Cleanliness:** Good for a 4L model. It includes a quantitative ablation story but no clean single fit number.
- **Suggested primitive:** `offset_in(S, d)`: the previous occurrence of a token in class S, i.e. a positional offset counted only over tokens in S. In D-RASP this is "k is last in S before q", a generalisation of the existing "k is last".

### 1.6 Successor heads
- **Source:** Gould, Ong, Ogden & Conmy 2023, arXiv:2312.09230. Found across GPT-2, Pythia and Llama-2 (31M–12B). GPT-2 small head ≈9.1 **[re-check index]**.
- **What it does:** OV maps a token in an ordinal sequence to its successor ("Monday"→"Tuesday", "3"→"4", "March"→"April", "B"→"C"). It works via shared **mod-10 features** found with an SAE on MLP0 outputs. Vector arithmetic on these features edits the predicted successor.
- **Matrix form:** effective OV ≈ the permutation matrix P_succ restricted to each ordinal class (numbers, days, months, letters, ordinals), with mostly-diagonal structure elsewhere. Reported as top-1 "succession score" accuracy over the token classes, high for numbers and months but lower for others. They also report interpretable polysemanticity (succession and acronym/other roles) in a Pythia head.
- **Suggested primitive:** `succ(O, k)`: project P[x, O(rank(x)+k)] for an ordering O of class S. Here k = +1 is successor, k = −1 predecessor, and k = 0 is `copy` on S.

### 1.7 Copy suppression
- **Source:** McDougall, Conmy, Rushing, McGrath & Nanda 2023, arXiv:2310.04625. GPT-2 small, head L10H7 (and 11.10).
- **What it does:** If earlier layers predict token t (t is in the residual's unembedding direction) and t appears earlier in context, the head attends to that earlier t and writes −t.
- **Matrix form:**
  - QK ≈ +I between the *predicted* token (W_U-side query) and the key's token (effective embedding). This is equality between an output-space variable and a context token.
  - OV ≈ −I on tokens. Most tokens are in the bottom few of their own OV column (≈85% in bottom-10 **[re-check]**).
- **Cleanliness:** High. The weights-based copy-suppression-preserving ablation explains **76.9%** of L10H7's effect. Copy suppression also accounts for **39%** of IOI self-repair. It improves calibration, and it reinterprets IOI's negative name movers.
- **Suggested primitive:** `copy(−)` (= suppress). Also an `eq` select whose query variable is the *running prediction*. D-RASP needs a way to name "the current top logit" as a categorical variable, perhaps via an aggregate of a project.

### 1.8 Gendered pronouns and other ACDC circuits
- **Sources:**
  - Conmy et al. 2023, ACDC, arXiv:2304.14997. Benchmarks: IOI, greater-than, docstring, induction, tracr, gendered pronouns.
  - Mathwin et al. 2023, "Identifying a preliminary circuit for predicting gendered pronouns in GPT-2 small" (LessWrong/itch.io report; no arXiv).
- **What it does:** Heads at the final position attend to the subject name. The OV (with later MLPs) maps a male/female name to " he"/" she".
- **Matrix form:** OV ≈ rank-one-per-class: P[x, y] = 1[x ∈ Male]·1[y = " he"] + 1[x ∈ Female]·1[y = " she"]. This is a *class→token* map, not a copy.
- **Cleanliness:** Weak. The work is preliminary, and I could not verify head indices **[unsure]**. ACDC's headline result is recovering IOI-style edges (68 of ~32k edges for one task).
- **Suggested primitive:** `cls_out(π → T)`: a project that sends class π_i to output set T_i. This is the project-side twin of `cls`.

### 1.9 Attention sinks / BOS heads
- **Sources:**
  - Xiao et al. 2023, arXiv:2309.17453 (StreamingLLM attention sinks).
  - Gu et al. 2024, arXiv:2410.10781 ("When attention sink emerges").
  - Cancedda 2024, arXiv:2402.09221 (dark signals).
  - Kobayashi et al. 2020, arXiv:2004.10102 (small value norms on special tokens).
  - In GPT-2 many heads put most mass on position 0 by default.
- **What it does:** BOS acts as a no-op target. A head that attends to it is effectively "off". Many heads are **conditional**: they attend to a content match if one exists, and otherwise to BOS.
- **Matrix form:** QK = large constant on key = BOS, plus a match term. OV(BOS) ≈ 0 (small value norm).
- **Cleanliness:** Very robust phenomenon. Its role as "default/gating" is argued, but not fitted per head.
- **Suggested primitive:** `sink` (exists). The new piece is a *default* combinator, `match_or_sink(s)`, which makes "if no match then no-op" explicit. This is how D-RASP should express existence-gated heads (duplicate-token, copy suppression).

### 1.10 Positional, local and recency heads
- **Sources:**
  - Voita et al. 2019, arXiv:1905.09418 (positional, syntactic and rare-token heads in NMT).
  - Clark et al. 2019, arXiv:1906.04341 (BERT offset ±1 heads, [SEP]/[CLS] heads).
  - Kissane 2024: "short-range context" vs "long-range context" attention-SAE feature families in GPT-2 small.
- **What it does:** Attends to a window of recent tokens, roughly uniform or decaying. Used for bag-of-recent-tokens context.
- **Matrix form:** M[q, k] = −λ(q−k) for k ≤ q (exponential recency after softmax), or 1[q−w ≤ k ≤ q].
- **Cleanliness:** Qualitative. Pure offset heads (±1, ±2) are the cleanest.
- **Suggested primitive:** `window(w)` or `recency(λ)`. Offset(d) is the w=1 limit, and uniform is the w=∞ limit.

### 1.11 MLP-side: n-grams, detokenisation, token-class detectors, prediction/suppression neurons
- **Sources:**
  - Gurnee et al. 2023, arXiv:2305.01610 (sparse probing; detokenisation/n-gram neurons, Pythia).
  - Gurnee et al. 2024, arXiv:2401.12181 (universal neurons across GPT-2 medium seeds: unigram, alphabet, position, prediction, suppression, partition and entropy neurons).
  - Voita et al. 2023, arXiv:2309.04827 (n-gram/token-detector neurons in OPT).
  - Nanda et al. 2023, "Fact Finding" (AF): early MLPs detokenise multi-token names.
  - Feucht et al. 2024, arXiv:2406.20086 (token erasure / implicit vocabulary).
  - Lad et al. 2024, arXiv:2406.19384 (a "detokenisation" stage in early layers).
  - Stolfo et al. 2024, arXiv:2406.16254 (entropy/confidence neurons).
- **What it does:**
  - Early MLPs map (prev_tok, tok) n-grams to a "word" feature. This is a lookup over a Cartesian product.
  - Token-class neurons fire on a set S of tokens.
  - Late prediction neurons are rank-one class→token boosts. Suppression neurons are their negative.
  - Entropy neurons scale confidence (near-null-space of W_U).
- **Matrix form:** detok = a table T[(t_{−1}, t_0)] → word id (sparse). Class neuron = 1[tok ∈ S]. Prediction neuron = u·1[x∈A] with W_out·W_U ≈ +1_B (or −1_B).
- **Cleanliness:** Neuron-level, with good precision/recall reported for individual neurons. They are clearly superposed, and no compact global fit is given.
- **Suggested primitives:**
  - `ngram(n)`: combine + lookup, i.e. existing `combine` with a name.
  - `in(S)`: class-membership feature. D-RASP's `threshold` on a select over tokens partially covers it, but a token-partition op is cleaner.
  - Prediction/suppression neurons = `cls_out`.

### 1.12 Fuzzy / semantic induction
- **Sources:** Olsson 2022 (fuzzy and translation induction); Feucht et al. 2025, arXiv:2504.03022 ("dual-route model of induction": token- vs concept-induction heads, Llama-2 **[not GPT-2]**).
- **Matrix form:** QK ≈ block-diagonal over a similarity partition (synonyms, case and leading-space variants " John"/"John", translations). OV ≈ +I within the class, or a class→canonical token map.
- **Suggested primitive:** `eq[π]` (equality modulo partition π). `eq` is `eq[π_finest]`.

### 1.13 Low-rank / bilinear structure and head typing
- **Head typing and polysemanticity:**
  - Kissane 2024: ≥90% of GPT-2-small heads are polysemantic, so per-head "one primitive" labels will often be a *dominant* term plus residue.
  - Merullo 2024: communication is low-rank, and SVD of W_QK/W_OV predicts head interactions.
- **Weight-SVD and bilinear analyses:**
  - Millidge & Black 2022, "The singular value decompositions of transformer weight matrices are highly interpretable" (LessWrong): top singular vectors of OV are often token-class directions.
  - Kamath et al. 2025, "Tracing attention computation through QK" (transformer-circuits.pub) **[unsure of exact title]**.
  - Bilinear-layer work (Sharkey 2023, arXiv:2305.03452; Pearce et al. 2024, arXiv:2410.08417) shows bilinear MLPs decompose into interpretable low-rank interaction matrices.
- **Tigges et al. 2023, arXiv:2310.15154:** sentiment is a linear direction, and a "summarisation" motif aggregates sentiment at punctuation. That motif is an aggregate keyed on a token class (commas/periods): select = `cls(any, S_punct)`.
- **Implication:** the right basis for named primitives is **low-rank + identity-like templates over token classes**: I, −I, P_succ, 1_A 1_B^T, block-diagonal π, triangular order. These are exactly the shapes that recur.

---

## 2. Evaluation of the proposed candidate list

D-RASP matrices are tables over categorical values, so each candidate is judged as a *template* for such a table.

| Candidate | D-RASP reading | Verdict |
|---|---|---|
| Feature matching q^T k | Any select is already a bilinear form q^T M k. Unrestricted M = "any select". | **Too general** to be a named primitive. Specialise to `eq` (M = I), `eq[π]` (block-diagonal) and signed versions. These cover duplicate-token, induction, copy-suppression QK and name-mover inhibition. |
| Rank-one q^T u v^T k | M = u v^T. With u, v binarised to sets A, B: "query ∈ A and key ∈ B". | **Useful, specialise** to `cls(A,B)` with indicator vectors (optionally a weight w). Motivated by IOI (END × Names), greater-than (slot × years), sentiment summarisation (any × punct) and S-inhibition (END × dup-flag). With real-valued u, v it stops being readable, so report it as a set plus a residual. The same template serves project (`cls_out`). |
| Gating x⊙y | Element-wise product of two variables means a joint condition, i.e. an AND of two categorical variables. | **Already covered** by MLP `combine` (Cartesian product) + lookup/threshold. Products of select scores also arise naturally when a select has two (q,k) pairs, since log-scores add. Do not name it separately. At most, add `and` as an alias of combine+threshold. |
| Thresholding 1[x>τ] | Exists (threshold/harden). | **Already covered** for scalars/counts. The GPT-2 need is different: a *comparison between two ordinal variables* or an ordinal variable vs output tokens (greater-than). Specialise as `order(op, O)`. |
| Rectification max(0,x) | The MLP nonlinearity itself. In a categorical program it has no readable meaning: after tabulation, every MLP is already a lookup. | **Drop.** It is an implementation detail, not an algorithmic step. Its observable effect (one-sided: "boost only if present") is captured by `threshold(exists)` and `match_or_sink`. |
| Signed diagonal diag(w)x | Project/select M = diag(w). With w ∈ {+1, −1, 0}·1_S it equals copy or suppress restricted to set S. | **Useful if quantised.** Name it `copy(sign, S)` and do not expose per-token w. Motivated by name movers (+, S = Names), negative name movers and copy suppression (−). Per-token weights should go into a residual/fit report. |
| Permutation Px | Project M = P. | **Useful but specialise.** Arbitrary permutations of the vocabulary are unreadable. Restrict to `succ(O,k)` (shift along a declared ordering of a token class) and named fixed maps (case/space normalisation, detok canonicalisation) declared as `map(f)` with f from a small dictionary. Motivated by successor heads. |

Missing from the candidate list but recurring in GPT-2: **order/triangular comparison** (greater-than), **partition-equality** (fuzzy induction), **class-restricted offset / previous-in-class** (docstring, list indexing per Merullo), **windowed recency** (local heads), and **default-to-sink gating** (BOS heads).

---

## 3. Proposed minimal library (11 primitives, 4 already present)

Below, V is the token vocabulary and S, A, B ⊆ V are token sets. π is a partition, and O is an ordering of a set S. Sign σ ∈ {+1, −1}.

| # | Name | D-RASP op string | Matrix form | Parameters | Motivating circuits |
|---|---|---|---|---|---|
| 1 | offset (exists) | `select(q=pos, k=pos, op=offset(d))` | M[i,j] = 1[j = i−d] | d ≥ 0 | prev-token heads 2.2/4.11, BERT ±1 |
| 2 | window | `select(q=pos, k=pos, op=window(w))` | M[i,j] = 1[i−w ≤ j ≤ i] (or −λ(i−j)) | w (or λ) | local/short-range heads (Kissane 2024; Voita 2019) |
| 3 | sink (exists) + default | `select(..., op=X).or_sink()` | M' = [M ; c·e_BOS], OV(BOS)=0 | margin c | attention sinks (Xiao 2023), conditional heads |
| 4 | eq | `select(q=X, k=Y, op=eq[π, σ, excl_self])` | M = σ·Σ_c 1_c 1_c^T (π finest ⇒ σI) | partition π (default identity), sign σ, exclude-self | duplicate-token, induction, copy-suppression QK, S-inhibition effect on movers, fuzzy induction |
| 5 | cls | `select(q=X, k=Y, op=cls(A,B,w))` | M = w·1_A 1_B^T | sets A, B; weight w | IOI movers (END×Names), greater-than (slot×YY), sentiment summarisation (×punct), S-inhibition (END×dup) |
| 6 | prev_in | `select(q=pos, k=pos, op=prev_in(S, d))` | M[i,j] = 1[j is the d-th most recent position < i with tok ∈ S] | S, d | docstring arg tracking, list-position pointers (Merullo 2024) **[speculative]** |
| 7 | copy (exists, extended) | `project(inp=X, op=copy(σ, S))` | P = σ·diag(1_S) | sign σ, set S (default V) | name movers (+), negative NMs and copy suppression (−), induction (+) |
| 8 | succ | `project(inp=X, op=succ(O, k))` | P[x, O(r(x)+k)] = 1 for x ∈ S | ordering O of S, shift k | successor heads (Gould 2023) |
| 9 | order | `project(inp=X, op=order(O, op∈{<,≤,>,≥}))` | P[x,y] = 1[r(y) op r(x)] (triangular) | ordering O, relation | greater-than MLPs 8–11 (Hanna 2023) |
| 10 | cls_out | `project(inp=X, op=cls_out(π→T, σ))` | P = σ·Σ_c 1_{π_c} 1_{T_c}^T | partition π of inputs, target sets T_c, sign | gendered pronouns, prediction/suppression neurons (Gurnee 2024), class→canonical map for fuzzy copy |
| 11 | ngram / in (MLP) | `mlp(inp=[t0,t-1,…], op=ngram(table))`, `mlp(inp=t, op=in(π))` | sparse lookup over the Cartesian product; partition indicator | n, table; partition π | detokenisation and n-gram neurons (Gurnee 2023; Voita 2023; Nanda 2023), token-class detectors |

Existing primitives kept as-is: "k is first/last", uniform, BOS/SEP, constants, and MLP sharpen/harden/threshold/equal/binned-difference/keep-one/combine. Note that `copy` = `succ(·, 0)` = `cls_out` with singleton classes and T_c = c, so the output primitives form a nested family. A decompiler should report the most specific one that fits.

**Fitting protocol suggestion.** For each matrix, fit each template by least squares on the matrix restricted to its support (e.g. top-k rows/columns by norm). Report the R² or variance explained, then name the best template above a threshold and keep a residual. This makes "≥90% polysemantic heads" (Kissane) visible as residual mass rather than forcing a wrong name.

### 3.1 Composition: induction
```
prev  = aggregate(select(q=pos, k=pos, op=offset(1)), v=tok)          # prev-token head (L4.11-like)
s_ind = select(q=tok, k=prev, op=eq)                                    # K-composition: M = I
ind   = aggregate(s_ind.or_sink(), v=tok)                               # default to BOS if no match
out  += project(inp=ind, op=copy(+1))                                   # OV ≈ +I
```
Variants:
- Fuzzy induction: `op=eq[π]`, with output `cls_out(π→canonical)`.
- Long-prefix induction: replace `prev` with `combine(prev, prev2)` and use `eq` on the pair.
- Docstring: replace `offset(1)` with `prev_in(S_args, 1)`.

### 3.2 Composition: IOI
```
# duplicate detection (dup-token / induction heads)
s_dup  = select(q=tok, k=tok, op=eq[excl_self]).or_sink()
dup    = aggregate(s_dup, v=pos)            # pointer to earlier copy (or BOS = none)
isdup  = mlp(inp=dup, op=threshold(exists))
# S-inhibition: from END, read which name/position is duplicated
s_inh  = select(q=in_END, k=isdup, op=cls({END},{True}))
inh    = aggregate(s_inh, v=pos)            # positional pointer (Merullo: low-rank position code); token variant: v=tok
# name movers: attend to names, minus the inhibited one
s_nm   = select(q=in_END, k=tok, op=cls({END}, Names))
       + select(q=inh, k=pos, op=eq[σ=-1])  # second (q,k) pair; scores add
nm     = aggregate(s_nm, v=tok)
out   += project(inp=nm, op=copy(+1, Names))   # name movers (9.9, 9.6, 10.0)
out   += project(inp=nm, op=copy(-1, Names))   # negative NMs (10.7, 11.10), weaker weight
```
Copy suppression (L10H7) fits the same pattern:
```
s = select(q=pred_tok, k=tok, op=eq).or_sink()
out += project(inp=aggregate(s, v=tok), op=copy(-1))
```
Here `pred_tok` is the running top-logit variable. D-RASP would need to expose it, which is an open design question.

Greater-than:
```
s  = select(q=slot, k=tok, op=cls({YEAR_SLOT}, YY))
yy = aggregate(s, v=tok)
out += project(inp=yy, op=order(O_00..99, >))
```

---

## 4. Open issues / caveats
- Several GPT-2 head indices and percentages above come from memory and are marked; verify them against the papers before quoting.
- Docstring is a 4L attention-only model, and concept induction is Llama-2. Their GPT-2-small analogues are plausible but not established here.
- IOI's S-inhibition is partly *positional* (Wang 2022; Merullo 2024), so a faithful D-RASP IOI program probably needs the `inh` aggregate to carry position, not just token.
- `prev_in(S,d)` is the most speculative primitive. It may be expressible as a two-step program (count-in-S, then offset on counts) with existing ops, in which case it should be a macro rather than a primitive.
- Real GPT-2 matrices are polysemantic. Primitives should be fitted as dominant low-rank/identity templates with a reported residual, not exact equalities.
