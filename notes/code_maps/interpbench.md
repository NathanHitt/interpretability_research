# InterpBench SIIT models: loading, inputs/outputs, ground-truth RASP programs, circuits, and gotchas

Everything below comes from reading the code, plus scratch scripts run without transformer_lens, jax or iit. Those scripts:
- rebuilt each case's token map and output classes with tracr's own code;
- checked them against the `d_vocab`, `d_vocab_out`, `n_layers` and `attention_dir` of every non-IOI case in the metadata (84 of 84 match);
- ran a plain-torch forward pass on downloaded models 103, 106 and 11. All three get **100%** position and sequence accuracy against the RASP labels at full sequence length.

No repo files were modified and nothing was installed. I did download `edges.pkl` for cases 2, 3 and 4 into the scratchpad only.

Scratch artifacts (absolute paths):
- `/private/tmp/claude-501/-Users-nathanhittesdorf-Desktop-interpretability-research/70f7dc83-11b9-4d30-afff-4ba4f5696cbf/scratchpad/analyze_cases.py`: imports tracr's compiler front-end without jax, and stubs out the heavy `circuits_benchmark` modules.
- `/private/tmp/claude-501/-Users-nathanhittesdorf-Desktop-interpretability-research/70f7dc83-11b9-4d30-afff-4ba4f5696cbf/scratchpad/out.json`: for **every** case, the token map, output values, op counts, per-layer component assignment and an example.
- `/private/tmp/claude-501/-Users-nathanhittesdorf-Desktop-interpretability-research/70f7dc83-11b9-4d30-afff-4ba4f5696cbf/scratchpad/verify_forward.py`: the plain-torch forward pass and accuracy check.

**Environment:** the project `.venv` is empty. System python 3.12 has torch 2.6, numpy, huggingface_hub, networkx and absl. It does **not** have transformer_lens, einops, jaxtyping, jax or iit. The uv cache has unpacked copies of tracr 1.0.0 (`~/.cache/uv/archive-v0/TWfHZjOk0JUMkqRc/tracr`) and transformer_lens 2.15.4 (`~/.cache/uv/archive-v0/DNN8H3Vjz_hYbHEr`). InterpBench pins TL 1.19.0 (`pyproject.toml:27`).

---

## 1. Loading an SIIT model

**Neither tracr nor iit is needed.** `ll_model_cfg.pkl` is a plain `dict`. Disassembling it with `pickletools` shows only three globals: `numpy.core.multiarray.scalar`, `numpy.dtype` and `torch.float32`. `edges.pkl` is a plain `list[tuple[str,str]]` with no globals at all. `ll_model.pth` is an `OrderedDict` state dict and loads with `weights_only=True`.

`interp_bench_model_loader.py:54-71` warns that some cases store a `HookedTransformerConfig` object instead of a dict. Unpickling those would need transformer_lens. Cases 103, 106 and 11 are dicts; the rest are unchecked.

State-dict keys and shapes, using case 103 as the example (L=3, d_model=24, H=4, d_head=6, d_mlp=96, d_vocab=13, d_vocab_out=11, n_ctx=10):

| Key | Shape |
|---|---|
| `embed.W_E` | [13, 24] |
| `pos_embed.W_pos` | [10, 24] |
| `blocks.l.attn.W_Q`, `W_K`, `W_V` | [H, d_model, d_head] |
| `blocks.l.attn.b_Q`, `b_K`, `b_V` | [H, d_head] |
| `blocks.l.attn.W_O` | [H, d_head, d_model] |
| `blocks.l.attn.b_O` | [d_model] |
| `blocks.l.attn.mask` | [10, 10], always lower-triangular, even for bidirectional models |
| `blocks.l.attn.IGNORE` | scalar `-inf` |
| `blocks.l.mlp.W_in` | [d_model, d_mlp] |
| `blocks.l.mlp.b_in` | [d_mlp] |
| `blocks.l.mlp.W_out` | [d_mlp, d_model] |
| `blocks.l.mlp.b_out` | [d_model] |
| `unembed.W_U` | [d_model, d_vocab_out] |
| `unembed.b_U` | [d_vocab_out] |

There are no LayerNorm parameters.

**Option A, with transformer_lens.** This mirrors `interp_bench_model_loader.py:55-71`:
```python
import pickle, torch
from transformer_lens import HookedTransformer, HookedTransformerConfig
cfg = pickle.load(open(f"{d}/ll_model_cfg.pkl", "rb"))
if isinstance(cfg, dict):
    cfg["device"] = "cpu"            # pickles say 'cuda'
    cfg = HookedTransformerConfig.from_dict(cfg)
else:
    cfg.device = "cpu"
model = HookedTransformer(cfg)
model.load_state_dict(torch.load(f"{d}/ll_model.pth", map_location="cpu"))
model.eval()
```
The cfg already sets `use_attn_result`, `use_split_qkv_input` and `use_hook_mlp_in` to True. Those are what create the hook names used in `edges.pkl` (`blocks.L.hook_q_input[h]`, `attn.hook_result[h]` and so on). Newer pickles contain the keys `load_in_4bit`, `num_experts` and `experts_per_token`, so use TL ≥ 1.19.

**Option B, plain torch (verified, ~20 lines).** See `verify_forward.py:forward`:
- `x = W_E[tok] + W_pos[:T]`
- for each layer: q, k and v via `einsum("bpd,hde->bphe")` plus bias; scores = `q·k / sqrt(d_head)` (`use_attn_scale=True`, `attn_scale` not stored, so TL's default of `sqrt(d_head)` applies); apply the causal `-inf` mask **only if `cfg["attention_dir"]=="causal"`**; softmax; `z = attn·v`; `x += einsum(z, W_O) + b_O`; then `x += gelu(x@W_in + b_in)@W_out + b_out`. TL's `"gelu"` is the exact `F.gelu`, not the tanh approximation. Attention and MLP are sequential within a layer (`parallel_attn_mlp=False`).
- `logits = x@W_U + b_U`

---

## 2. Inputs and outputs

### Token map

The token encoding comes from `HookedTracrTransformer.map_tracr_input_to_tl_input` (`hooked_tracr_transformer.py:142`), which calls tracr's `CategoricalEncoder` (`tracr/transformer/encoder.py:84-87`). Each token's id is its index in `sorted(BasisDirection("tokens", v) for v in vocab ∪ {"BOS","PAD"})`.

Tracr's `BasisDirection.__lt__` (`craft/bases.py:46`) falls back to comparing `str()` when the types differ. In practice:
- **int or float vocab:** ids `0..n-1` are the sorted values, then `BOS = n`, `PAD = n+1`. Example for `get_int_numbers_vocab()` = 0..10: ids 0..10 are the values, BOS=11, PAD=12, d_vocab=13.
- **lowercase-letter vocab:** `BOS=0, PAD=1, a=2, …`.
- **case 4:** `'('=0, ')'=1, BOS=2, PAD=3, a=4, b=5, c=6`.
- **word vocabs with uppercase (11, 20, 29, 31, …):** PAD ends up in the middle of the order.

**Do not hand-roll this rule.** Use the `token_map` lists in `out.json`, which come from tracr's own sort and match the cfg `d_vocab` for all 84 cases.

`TRACR_BOS="BOS"` and `TRACR_PAD="PAD"` are defined in `benchmark/vocabs.py:5-6`. `d_vocab = |vocab| + 2`.

### Sequence format

From `tracr_benchmark_case.py:243-293`:
- Each sequence is `[BOS] + sample + [PAD]*(max_seq_len - seq_len)`.
- `max_seq_len` includes BOS and defaults to 10 (`:325`); `min_seq_len` defaults to 4 (`:330`). Overrides: case 3 → 5, case 15 → 5, case 19 → 15, case 39 → 60. The cfg `n_ctx` always equals `max_seq_len`.
- Tracr is compiled with `max_seq_len - 1` positions (`:347`).

### How training data was generated

`iit_train.py:309` calls `case.get_clean_data(min_samples=20000, max_samples=120_000, seed=args.seed)` with the default `variable_length_seqs=False`. So **`min_seq_len` is set to `max_seq_len`, and every training sequence is full length with no PAD** (`tracr_benchmark_case.py:147-150`).

- **Branch selection:** `get_total_data_len()` (`:208`) computes `Σ_{l=min-1}^{max-1} |V|^l`. If that falls between 20k and 120k, the code enumerates every full-length sequence (`gen_all_data`; for 3-letter vocabs that is 3^9 = 19,683). Otherwise it calls `sample_data(120000)`, which uses `np.random.choice` with replacement.
- **Seeding:** numpy, random and torch are all seeded with `seed` (67 per `meta.json`).
- **Split:** `train_test_split(test_size=0.2, random_state=42)`.
- **Custom balanced samplers:** cases 1, 5, 17, 89, 94, 108, 109, 124, 125 and 129 override `sample_data`. Of the cases you asked about, only 124 does.

### Labels

Labels come from **running the compiled Tracr model**, not from the RASP program. `TracrDataset.get_encoded_dataset` (`tracr_dataset.py:54-67`) takes the argmax of the HL logits, forces BOS to class 0 and one-hot encodes. Numerical cases keep the raw HL output.

**Generating data without the tracr compiler is possible.** `rasp.tokens`, `Select`, `Aggregate` and friends are pure python + numpy + absl. `case.get_correct_output_for_input(sample)` simply evaluates the program (`:295-299`). The case files import heavy modules (`tracr_benchmark_case`, `hooked_tracr_transformer`), so stub those, as `analyze_cases.py` does, or copy the `get_program` functions.

One known gap: RASP outputs `None` in some positions (Aggregate default / SequenceMap returning `None`; cases 13, 19, 21, 24, 58 among others). `None` is **not** one of the output classes. The compiled model then produces a roughly zero output vector, and its argmax is probably class 0. I could not verify this without jax. Either map `None` to class 0 or mask those positions.

### Reading the outputs

- **BOS is excluded everywhere.** Examples: `TracrModelPair.get_label_idxs = Ix[:, 1:]` (`utils/iit/tracr_model_pair.py:8`), `l2_metric`/`kl_metric` with `discard_bos_token` (`metrics/validation_metrics.py:47`), and `iia.py:161`. **PAD positions are not masked.**
- **Categorical:** take the argmax over `d_vocab_out`. Output index i maps to `sorted(output value set)[i]`; tracr sorts the sink's `OUTPUT_BASIS`. Validation uses KL on log-softmax and accuracy = all positions equal (`iia.py:167-193`). The `out_values` lists are in `out.json`.
- **Numerical:** `d_vocab_out = 1`. Read `logits[..., 0]`. The metric is L2 (`validation_metrics.py:52-56`) and accuracy is `isclose(atol)`, with `atol = 0.05` in `meta.json`. The training loss is presumably MSE inside the iit package (iit is unavailable locally, so this is unverified).

### Categorical vs numerical, all 84 non-IOI cases in the metadata

Computed with `rasp.is_categorical(sink)` and cross-checked against `d_vocab_out`.
- **NUMERICAL (3):** 3, 4, 39
- **CATEGORICAL (81):** 2, 7, 8, 11, 13, 14, 15, 18, 19, 20, 21, 24, 25, 26, 29, 30, 31, 33, 34, 35, 36, 37, 40, 41, 43, 44, 45, 46, 49, 50, 51, 52, 53, 54, 55, 56, 58, 60, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 75, 77, 79, 80, 82, 83, 84, 85, 86, 87, 90, 91, 93, 95, 97, 101, 102, 103, 104, 105, 106, 110, 111, 113, 114, 121, 122, 123, 124, 129, 130
- **Not tracr cases:** `ioi` and `ioi_next_token` (GPT-2-sized; skip them).
- **Bidirectional** (`supports_causal_masking()` returns False, so cfg `attention_dir='bidirectional'`): 2, 7, 13, 14, 18, 25, 44, 45, 58, 63, 67, 71, 82, 93, 97, 103, 110, 111, 113, 124, 129. All others are causal.

---

## 3. Ground-truth RASP programs for the requested cases

Every program lives in `circuits_benchmark/benchmark/cases/case_<id>.py`, in `get_program`. Shared helpers are in `circuits_benchmark/benchmark/common_programs.py`: `make_length` (`:8`), `make_hist`, `make_reverse`, `shift_by`, `make_frac_prevs`, `make_pair_balance` and `make_unique_token_extractor`.

**How to read the table:**
- **Op counts** are taken from tracr's compiled graph. `sel` = Select, `aggC`/`aggN` = categorical/numerical Aggregate, `SW` = SelectorWidth, `map` = Map, `sqm` = SequenceMap, `lsm` = LinearSequenceMap.
- **Nested Maps** are merged into a single Map by `rasp.Map(simplify=True)`. Selects defined but never used (for example case 58's `first_half_selector`) do not appear.
- **"Placement"** gives the tracr layer and head in the HL model. The LL correspondence is the identity for layer and head index (`utils/iit/correspondence.py:155-186`); the one exception is case 3 (see §4). MLP nodes are the whole MLP.
- **SelectorWidth** always takes **one head plus the MLP of the same layer**.
- **LL size** is `n_layers = max(2, HL layers)` and `n_heads = max(4, ·)` (`utils/iit/ll_cfg.py:63,77`). The extra heads and layers are outside the circuit.
- Only cases 3 and 4 have numerical aggregates; all other requested cases use categorical aggregates only.

| case | task | dir / type | LL L, d_model | ops | placement (HL = LL) |
|---|---|---|---|---|---|
| 2 | reverse; 26 letters (BOS0, PAD1, a..z = 2..27; out a..z = 0..25) | bidir, cat | 4, 56 | sel 2, aggC 1, SW 1, map 1, sqm 1 | L0H0 + L0 MLP = length (SW over `Select(tok,tok,TRUE)`); L1 MLP `opp_idx = length - indices`; L2 MLP `opp_idx - 1`; L3H0 `Aggregate(Select(indices, opp_idx, EQ), tokens)` |
| 3 | frac of 'x' so far; vocab {a,b,c,x}, n_ctx 5 | causal, **num** | 2, 12 | sel 1, **aggN 1**, map 1 (numerical) | L0 MLP `is_x = tokens=="x"`; L1 **head 2** (override) numerical mean over `Select(indices,indices,LEQ)` |
| 4 | pair balance `(`/`)` | causal, **num** | 2, 20 | sel 2, **aggN 2**, map 2 (numerical), lsm 1 | L0 MLP `bools_open`/`bools_close`; L1H0 opens and L1H1 closes (frac_prevs, LEQ); L1 MLP `LinearSequenceMap(opens, closes, 1, -1)` |
| 7 | histogram; {a,b,c}; out 0..9 | bidir, cat | 2, 17 | sel 1, SW 1 | L0H0 + L0 MLP = SW(`Select(tok,tok,EQ)`) |
| 8 | identity (trivial) | causal, cat | 2, 4 | map 1 | L0 MLP only |
| 13 | trend vs next token; vocab {0,1,2}; out [constant, decreasing, increasing]; last position is None | bidir, cat | 2, 20 | sel 1, aggC 1, sqm 1 | L0H0 `shift_by(-1)` (`Select(idx,idx,q==k-1)`); L0 MLP SequenceMap(compare) |
| 14 | count of 'a'; out 0..9 | bidir, cat | 2, 8 | sel 1, SW 1 | L0H0 + L0 MLP |
| 18 | rare/common/frequent; {a..e} | bidir, cat | 2, 26 | sel 2, SW 2, sqm 1 | L0H0 hist SW, L0H1 length SW, L0 MLP decodes both; L1 MLP SequenceMap(freq, total) |
| 19 | remove consecutive duplicates; n_ctx 15; None outputs | causal, cat | 2, 32 | sel 1, aggC 1, sqm 1 | L0H0 `shift_by(1)`; L0 MLP `x if x!=y else None` |
| 21 | unique tokens; None outputs | causal, cat | 4, 50 | sel 2, aggC 1, SW 1, sqm 2 | L0 MLP `(tok, idx)` SequenceMap; L1H0 + L1 MLP SW(occurrence selector); L2 MLP `i if count==1 else -1`; L3H0 Aggregate |
| 24 | "first occurrence" (actually identity via `Select(idx,idx,EQ)`) | causal, cat | 2, 36 | sel 1, aggC 1 | L0H0 only |
| 26 | token × (i+1) (trivial); 27 output classes | causal, cat | 2, 21 | sqm 1 | L0 MLP SequenceMap(tokens, indices) |
| 44 | count of elements greater than self; out 0..9 | bidir, cat | 2, 24 | sel 1, SW 1 | L0H0 + L0 MLP = SW(`Select(tok,tok,GT)`) |
| 45 | double first half; out {0..10, 12..20} | bidir, cat | 3, 24 | sel 1, SW 1, sqm 2 | L0H0 + L0 MLP length; L1 MLP `idx < len/2`; L2 MLP `x*(1+sel)` |
| 53 | +1 at odd indices | causal, cat | 2, 4 | map 1, sqm 1 | L0 MLP `indices % 2`; L1 MLP `tok + mark` (no attention at all) |
| 56 | zero every 3rd element | causal, cat | 2, 4 | map 1, sqm 1 | L0 MLP Map(indices); L1 MLP SequenceMap |
| 58 | mirror first half | bidir, cat | 3, 32 | sel 2, aggC 1, SW 1, sqm 1 | L0H0 + L0 MLP length; L1 MLP mirror-index SequenceMap; L2H0 `Aggregate(Select(idx, mirror, EQ), tokens)` |
| 63 | count of elements less than self | bidir, cat | 2, 24 | sel 1, SW 1 | L0H0 + L0 MLP = SW(`Select(tok,tok,LT)`) |
| 82 | halve second half; 16 output classes incl. 0.5 steps | bidir, cat | 4, 24 | sel 1, SW 1, map 1, sqm 2 | L0H0 + L0 MLP length; L1 MLP `len//2`; L2 MLP `idx >= half`; L3 MLP `x/2 if cond` |
| 93 | swap pairs (odd n) | bidir, cat | 3, 20 | sel 2, aggC 1, SW 1, sqm 1 | L0H0 + L0 MLP length (`Select(idx,idx,TRUE)`); L1 MLP swap-index SequenceMap; L2H0 Aggregate |
| 103 | swap consecutive | bidir, cat | 3, 24 | same as 93 | same as 93 |
| 106 | zero all but index 1 (trivial) | causal, cat | 2, 4 | sqm 1 | L0 MLP only; LL layer 1 entirely outside the circuit |
| 111 | last element at position 0, else 0 | bidir, cat | 3, 24 | sel 2, aggC 1, SW 1, map 1, sqm 1 | L0H0 + L0 MLP length; L1 MLP `len - 1`; L2H0 Aggregate last; L2 MLP SequenceMap(x, idx) |
| 113 | invert if sorted; vocab 0..29 | bidir, cat | 7, 88 | sel 4, aggC 2, SW 2, map 3, sqm 4 | L0H0 length SW, L0H1 shift Aggregate, L0 MLP (SW decode + `Map(idx→0)`); L1 MLP avg_idx + checks; L2H0 + L2 MLP SW(zero_selector) + diff; L3 MLP invert_decider; L4 MLP product; L5 MLP inverter; L6H0 Aggregate |
| 124 | all elements equal → {0,1}; custom balanced sampler | bidir, cat | 3, 24 | sel 2, SW 2, map 2 | L0H0 + L0 MLP SW(`tok != tok`) (+ `Map(idx→0)`); L1H0 + L1 MLP SW(checks == 0); L2 MLP final Map |

Op counts and placements for every other case are in `out.json` (`ops`, `assembled_components`).

---

## 4. Ground-truth circuit files

- **`edges.pkl`** is a `list[(src, dst)]` of TL hook names. Heads are written as `name[h]`, for example `blocks.1.attn.hook_result[2]`, `blocks.L.hook_{q,k,v}_input[h]`, `blocks.L.attn.hook_{q,k,v}[h]`. Other nodes: `hook_embed`, `hook_pos_embed`, `blocks.L.hook_mlp_in`, `blocks.L.hook_mlp_out`, and the sink `blocks.<last HL layer>.hook_resid_post`.
  - The sink is the last **HL** layer, not necessarily the LL model's last layer. For case 106 it is `blocks.0.hook_resid_post` in a 2-layer model.
  - The parser is in `DEMO_InterpBench.ipynb`, function `get_tpr_fpr_for_acdc_circuit`: split on `[`.
  - There are two formats:
    - **Older** (cases 3, 4, 11): input → `hook_q_input` → `hook_q`, and `hook_result` → next node.
    - **Newer** (cases 2, 103, 106): adds `hook_q/k/v[h]` → `hook_result[h]` and `hook_mlp_in` → `hook_mlp_out`. It also contains spurious edges such as `blocks.0.attn.hook_q[0]` → `blocks.1.hook_mlp_in`, which come from the alignment logic in `transformers/tracr_circuits_builder.py:100-123`.

  **Recommendation:** for the set of in-circuit components, regex the nodes. Heads: `blocks\.(\d+)\.(?:attn\.hook_result|hook_[qkv]_input|attn\.hook_[qkv])\[(\d+)\]` gives (layer, head). MLPs: `blocks\.(\d+)\.hook_mlp_(in|out)`. Do not rely on the edges themselves.
- **Head index correspondence:**
  - HL head j in tracr layer i maps to LL `blocks.i.attn.hook_result[:, :, j, :]`. The MLP maps to `blocks.i.mlp.hook_post` with `Ix[[None]]`.
  - Code: `TracrCorrespondence.build_tracr_base_corr` and `_build_corr_combining_info` (`utils/iit/correspondence.py:47-186`).
  - The only override is **case 3**: `frac_prevs` maps to LL head **2** (`correspondence.py:20-25`). Its `edges.pkl` confirms `[2]`.
  - No case shows a disagreement between tracr's assembled layer numbers and this correspondence (`corr_mismatch` in `out.json`).
  - You can derive the correspondence for any case without the files: compile with tracr's front-end (`analyze_cases.py`, no jax) and read `assembled_components`.
- **`meta.json`** holds the SIIT training args only, for example `{atol 0.05, lr 1e-3, behavior_weight 0.4, strict_weight 0.4 or 0.7, iit_weight 1, epochs 1000, model_pair 'strict', seed 67, batch_size 256, include_mlp false, siit_sampling 'sample_all', …}`. Case 11 has a short legacy version. It contains no circuit information. In the metadata, `include_mlp` has no effect for tracr cases: `TracrBenchmarkCase.get_correspondence` ignores the kwarg.
- **`benchmark_metadata.json`** has 86 cases: 84 tracr cases plus the two IOI cases. Each entry has `case_id`, `files`/URLs, `max_seq_len`, `min_seq_len`, `task_description`, `training_args`, `transformer_cfg` and `vocab` (the raw vocab without BOS/PAD, in sorted order). `transformer_cfg` is a dict for some cases and a truncated string repr for others. This file does not include the 69 models added in v3. d_model varies from 4 to 200 (case 97); it is not usually 4 for cases that use attention.

---

## 5. Gotchas

1. **Only feed full-length sequences** (length `n_ctx`, no PAD). That is the only training distribution. The check showed:
   - Bidirectional case 103 with 2 PADs drops to 87% position accuracy and **8% sequence accuracy**.
   - Causal cases (106, 11) are unaffected, since PAD only comes after the real tokens.
2. **BOS is always position 0** and is excluded from every loss and metric. The output at BOS is garbage.
3. **Do not infer the mask from the `attn.mask` buffer.** It is stored lower-triangular even for bidirectional models; TL applies it only when `attention_dir=='causal'`. Read `attention_dir` from the cfg. 21 cases are bidirectional, including 2, 7, 13, 14, 18, 44, 45, 58, 63, 82, 93, 103, 111, 113 and 124 from your list.
4. **Attention scale:** `use_attn_scale=True` with scale `sqrt(d_head)` (1.0 when d_head=1). `scale_attn_by_inverse_layer_idx=False`. No LayerNorm, no final norm, standard learned positional embeddings, exact GELU.
5. **Token id order is tracr's sort, not "BOS first".** For int vocabs BOS and PAD come last (ids n and n+1). Some string vocabs put PAD mid-vocabulary. `d_vocab` includes both BOS and PAD; PAD is never seen in training.
6. **Numerical cases (3, 4, 39)** have one output dim; compare raw values with atol 0.05 / L2. Case 39 has n_ctx 60 and d_model 120; case 3 has n_ctx 5.
7. **Output classes do not include `None`.** Positions where RASP gives `None` were labelled with the compiled Tracr model's argmax, probably class 0 (unverified). Mask them, or map them to class 0.
8. **Out-of-circuit components are not zero.** These are the extra heads (LL always has ≥ 4 heads per layer; tracr uses 1–2) and the extra layers (every 1-layer HL case gets a 2-layer LL). SIIT only trains them to have no effect under resample ablation. A causal-pruning decompiler should be able to prune them, which makes them a natural check.
9. **"Trivial" cases** (`is_trivial()` True: 8, 11, 20, 26, 29, 33, 35, 36, 37, 90, 106) are pure lookup tables in a single MLP. About 40 of the 84 cases are a single Map or SequenceMap with no attention. The cases with real attention structure are 2, 3, 4, 7, 13, 14, 18, 19, 21, 24, 25, 39, 44, 45, 58, 63, 67, 71, 82, 93, 97, 103, 110, 111, 113, 124 and 129.