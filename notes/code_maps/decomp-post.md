# Report: from a stage-3 pruning output directory to printed D-RASP code in `decompiling_transformers`

Scope is post-pruning only. All paths are relative to `crasp/scripts/patching/`, and every script must be run with that as the working directory, because imports are flat (`from convert_mlp import ...`) and the pickled `oa_vecs.pt` needs the `pruning_model` module to load.

I read everything and modified nothing. The one thing I executed was a stub harness in the scratchpad that calls `convert_config_to_code_qk_pruned` on a synthetic config, with `transformers` and `my_paths` replaced by stub modules. It worked, and its output is quoted in §3.

## 0. Blockers and inputs

**Environment blockers on this Mac**
- **`transformers` does not import.** `ImportError: huggingface-hub>=0.26.0,<1.0 required, found 1.23.0`. The saved models' `config.json` says `transformers_version: 4.56.2`, so pin to that.
- **`tyro` is missing.** Every CLI entry point uses it.
- **`transformer_lens` is missing.** It is needed to load InterpBench.
- **Present:** torch 2.6.0, matplotlib 3.8.2 (`plt.cm.get_cmap` still exists; it was removed in 3.9), sklearn 1.4.1, yaml.
- **`my_paths.py` does not exist in the repo.**
  - `convert_to_code.py:6-7` adds `streamlit_app/` to `sys.path` and runs `from my_paths import path_to_saved_model` at import time.
  - `convert_mlp.py:21` imports `convert_to_code`, so `run_convert_mlp.py`, `find_primitives_for_all_runs.py`, `show_heatmap.py` and `get_programs_and_heatmaps.py` all fail on import.
  - Fix: either create `streamlit_app/my_paths.py` containing `path_to_saved_model = "..."`, or do `sys.modules['my_paths'] = types.SimpleNamespace(path_to_saved_model="...")` before importing. The second form is what I used, and it works.
  - `path_to_saved_model` is only used when `plot_heatmaps=True` (`convert_to_code.py:166`).

**What the stage-3 pruning directory must contain**

| File | Content |
|---|---|
| `output.json` | `"result_patching_config_global_iteration_2"`, a config dict with string keys: `{"0": {"v": {"0": [...]}, "k": {"0": [...]}, "qk": {"0": [[q,k],...]}, "mlp": [...]}, ..., "lm_head": [...]}`. Also top-level `"acc_match"` and `"acc_task"`, which `get_programs_and_heatmaps.py:1408` requires (written by `patching.py:444-445`). |
| `config.yaml` | `model_name` (format `<task>-<arch>`; the task is `model_name.split("-")[0]`) and `split_mlps` (bool). |
| `oa_vecs.pt` | A pickled `pruning_model.OptimalQueryBiasVectors`. `hasattr(oa_vecs, "MLPs")` is True exactly when `split_mlps` was True; scripts branch on this instead of reading the yaml. |

**Activation-name grammar.** Names are strings read outer to inner, e.g. `attn_output-1-0-mlp-0-wte`, parsed with the regex `attn_output-\d+-\d+|mlp-\d+|lm_head|wte|wpe`.
- MLP output nodes are `mlp-{L}-{input_path}` when MLPs are split, and `mlp-{L}` when they are not.
- In attention, `"k"` lists hold key-only selectors (key against the learned `q_bias_term`); `"qk"` lists hold (q, k) pairs.

## 1. Minimal ordered sequence to get printed D-RASP code

There are three tiers. Tier A needs no compute. B and C add primitive replacement.

### Tier A: code from the pruned graph only, no MLP or attention primitives

```python
import json, yaml, sys, types
sys.modules['my_paths'] = types.SimpleNamespace(path_to_saved_model="")
from convert_to_code import convert_config_to_code_qk_pruned
cfg = json.load(open(exp/"output.json"))["result_patching_config_global_iteration_2"]   # keep STRING keys
split = yaml.safe_load(open(exp/"config.yaml")).get("split_mlps", False)
code, sel2cfg = convert_config_to_code_qk_pruned(cfg, split, {})   # pass {} not None if split=True
print("\n".join(f"{i+1}. {l}" for i,l in enumerate(code)))
```

`converted_mlp=None` crashes at `convert_to_code.py:483` (`path in converted_mlp`) when `split=True`. Unconverted split MLPs render as `new_X = element_wise_op(X)`; non-split ones render as `m1 = mlp(a+b)`.

### Step 1: MLP primitive matching

The core call is `convert_mlp(hooked_model, oa_vecs, orig_model, dataloader, logger)` (`convert_mlp.py:94`). When `split_mlps=False`, use `convert_mlp_multi_source` (`:312`) instead. Save the result with `torch.save(converted_mlp, exp/"converted_mlp.pt")`.

Script equivalent: `python run_convert_mlp.py --exp_path /ABS/exp --skip_vis` (`--do_test` is optional).
- **Path trick:** `"../../../patching_runs" / Path(abs)` resolves to `abs`, so an absolute `--exp_path` avoids editing `:27`.
- **Model path is not overridable:** `:55` and `:58` load `GPT2LMHeadModel.from_pretrained(f"../../../share/saved_models/{model_name}")`. The model must be an HF GPT-2 directory inside the repo's `share/saved_models/`.
- **Task registry:** `:62` calls `get_tokenizer_and_dataset_for_task(task_name, (0,150) or (0,50) with --range_50, 150, {"period_for_data":3})`. This is a hard-coded registry in `patching_data.py:538` (`get_tokenizer_for_task`), so InterpBench needs its own driver.
- **Other details:** batch size 128 (`:71`). The hooked model is built as `PruningModelWithHooksForQK(model, convert_keys_to_int(config), defaultdict(lambda:0), hasattr(oa_vecs,"MLPs"), logger)`, with `masks=torch.ones((1,1))` passed on every call.
- **Reads:** `output.json`, `config.yaml`, `oa_vecs.pt`. **Writes:** `post_process_logs.txt`, `converted_mlp.pt`.
- **Format:** `converted_mlp.pt` is `{path_str: (primitive, C)}`, where `primitive` is a str or tuple (e.g. `("exists", 3)`) and `C` is a `[prim_dim, d_model]` tensor. The reconstructed MLP output is `Y @ C`.
- **Optional visualization:** without `--skip_vis` it also writes `mlp_input_output.pt` (`:125`). For unembedding paths that is `{ "lm_head-…": (inp_cache, out_cache) }`, 20 bins × `[10, vocab, in_dim]`. For QK paths it is `{(q,k,layer,head): (q_inp, k_inp, out)}`; this branch uses KMeans with 5 clusters. Only latex and plots use it, so skip it.
- **What `convert_mlp` does:**
  1. For each `mlp-{L}-{inp}`, it finds the positions that actually matter, using a random test tensor and gradient magnitude > 1e-5.
  2. It traces the input variable as a distribution: one-hot tokens or positions, mixed by attention weights (`trace_mlp`, `:24`). It collects at least 20k rows.
  3. For each primitive it fits `C = pinv(Y) @ mlp_out`.
  4. If FVU < 0.6, it runs a forward pass with the reconstruction over at least 2000 sequences and measures match accuracy.
  5. It keeps the best primitive if accuracy ≥ 0.9. `no_op` gets a +0.01 bonus, and the search stops early if `no_op` scores > 0.92.
  6. An MLP that depends on an unconverted MLP is skipped.

### Step 2: attention and unembedding primitive matching

The core call is:

```
try_find_primitives(hooked_model, orig_model, iterable_dataset, 120, 200, collator,
                    MaskSamplerForQK(cfg_int), oa_vecs, tokenizer, converted_mlp,
                    task_name, exp/"attention_primitives",
                    search_method="greedy_search_then_round", hyperparameters=None)
```
(`find_primitives.py:15`)

**Config preparation.** Before the call, rebuild the config as in `find_primitives_for_all_runs.py:110-128`: int layer and head keys, `qk` entries as tuples (they must be hashable for `MaskSamplerForQK` and `AttentionInteraction`), and `"lm_head"` as a list. Use a fresh `GPT2LMHeadModel` instance for `hooked_model`, separate from `orig_model`, because `PruningModelWithHooksForQK` registers permanent hooks on the model.

**Script route:** `python find_primitives_for_all_runs.py --exp_path /ABS/exp --device cpu`. The absolute-path trick works for `BASE_PATH="PATH_TO_EXPERIMENTS"` (`:46`).
- **Must edit or symlink:** `PATH_TO_SAVED_MODELS="PATH_TO_SAVED_MODELS"` (`:49`, used at `:93` and `:96`). The alternative is a directory or symlink literally named `PATH_TO_SAVED_MODELS` in the working directory.
- **Fixed constants:** `PATH_TO_GOOD_MODELS_FILE="good_models.json"` (`:48`, only used with `--series_path`), `PRIMITIVES_SEARCH_TYPE` (`:43`), `num_test_step=200` and `batch_size=120` (`:88-89`).
- **Bug:** if `converted_mlp.pt` is missing, `:140` uses `hooked_model` before it is assigned (NameError). Always run Step 1 first.

**Writes, under `exp/attention_primitives/`:**
- `configs/{task_name}.json`, the input for Step 3.
- `accs_per_hyperparams/greedy_search_then_round.{0,1}/{task}.json`.
- `learning_logs/N.json`.
- `heatmaps/{task}/...` (PDF and PNG at 300 dpi). The final pass at `find_primitives.py:79` sets `save_matrices=True`, so these are always produced. To skip them, monkeypatch `attention_primitives_hook.plot_and_save_primitives_matrices` and `logits_primitives_hook.plot_and_save_primitives_matrices`; both are imported by name, so patch them in those modules.
- Logs go to `primitives_logs.txt` in the experiment directory.

**`configs/{task}.json` format** (`find_primitives.py:89-144`):

```json
{"primitives": {"<layer>": {"<head>": {"qk_interactions": [ITEM...], "k_interactions": [ITEM...]}},
                "lm_head": [ITEM...]},          // includes activation_name_to_keep=="vocab_bias"
 "config": <hooked_model.config>, "accuracy": {"before":..,"after":..}, "kl":{..}, "acc_match":{..}, "task_loss":{..}}
ITEM = {"activation_name_to_keep_k", "activation_name_to_keep_q"(null for k-only) | "activation_name_to_keep",
        "primitive": "10000.0 * predefined_primitive: diag;" | "projection[non-zero=N out of M][round]" | null,
        "predefined_primitive"?, "predefined_special_primitive"?, "scaling_factor_primitive"?, "replacement_matrix"? (nested list)}
```

**Search algorithm** (`primitives_search.py`):
1. **Greedy** (`:14`). Interactions are visited in dict order. For each one, primitives are tried in list order with scale 1e4 (`only_default_scalars=True`), and the first whose match accuracy ≥ `orig_acc_match × 0.96` is accepted. `uniform_zeros` is first in every list, so any selector that is close to uniform gets dropped.
2. **Rounding** (`:195`, `round_primitive.py`). Each leftover interaction's matrix (`q_dims × k_dims`, or `in_dims × vocab`) becomes a `MatrixRounder`.
   - It is trained with KL loss + λ·(L1-to-zero in stage 1, then L1-to-integer in stage 2), for 2000 steps per stage, with λ ∈ {0.1, 1e-2, 1e-4}. That is up to 12k training steps of batch 120, plus evaluations.
   - Rounding is kept per matrix if match accuracy ≥ 0.9 × original.
   - The best hyperparameter set is the one that zeroes the most entries, then has the highest accuracy, then the most full replacements.
3. **Evaluation** uses `try_primitives` (`try_primitives.py:20`): `num_test_step` batches pulled by iterating the dataset directly.

### Step 3: code text

Either:
- Call `generate_code_file(exp_path, dest_path)` (`get_programs_and_heatmaps.py:1352`). It writes `dest_path/generated_code.txt` and returns `(code_lines_numbered, heatmap_to_config, deleted, var_mapping, accs)`. Importing that module also pulls in `plot_for_mlp_interpretation` and `tyro`. Or:
- Call the function directly, which is simpler:

  ```python
  prims = json.load(open(next((exp/"attention_primitives/configs").glob("*.json"))))["primitives"]
  code, sel2cfg, var_map = convert_config_to_code_qk_pruned(cfg_strkeys, split, converted_mlp, True, prims, return_var_mapping=True)
  ```

**Skippable:** `run_pretty_example.py`, `get_programs_and_heatmaps.py` with `--run_all` (latex, the `TASK_TO_TOKENS_TO_SHOW` and `TASK_TO_DESCRIPTION` dicts at `:18-207`, and `extract_task_and_exp_name`, which requires the directory layout `newprune-<task>-<arch>-<date>/expNNN` and breaks for task names containing `-`), `show_heatmap` visualizations, and `good_models.json`.

**`good_models.json` format:** `{"chosen_exps": {"<series_dir_name>": "expNNN" | ""}}`. An empty string means no stage-3 success. It is only read by `--series_path` mode (`find_primitives_for_all_runs.py:69-72`) and `--run_all`.

## 2. Primitive inventory

### MLP, split mode (`patching_utils.get_mlp_primitives`; candidate list in `convert_mlp.py:101-108`)

The input `x` is a distribution over input dimensions.

| Primitive | Meaning |
|---|---|
| `no_op` | Identity. |
| `("sharpen", n)`, n ∈ {2,3,5} | `x^n`, renormalized. |
| `harden` | One-hot of the argmax. |
| `erase` | Constant 1-dimensional output (the MLP output is a constant). |
| `("exists", idx)` | `[x[idx] > 0.1, not]`. Tried for every input dimension. |
| `("forall", thr)`, thr ∈ {0.95,…,0.7} | Per-dimension `x > thr`, plus a "none" bucket ("is pure"). |
| `("equal", indices)` | All of `x[indices]` are equal (within 0.01). Only tried if dim ≥ 6, with `indices=range(dim-4)`, which assumes the last 4 dims are special tokens. |
| `("01balance", pow, 0)` | Clamp of `±(x1-x0)` raised to `pow`. Only tried if dim == 6 and the path contains `attn_output`. |
| `("ABbalance", pow, 0)` | Same using `x3-x2`. Only tried if dim == 8. |
| `("diff", i, j)` | `x_i - x_j` in 11 bins plus a BOS bin. Only tried if dim is 6 (indices 0,1) or 8 (indices 2,3). |

### MLP, multi-source mode (`convert_mlp.py:320`, `patching_utils.py:107`)

| Primitive | Meaning |
|---|---|
| `erase` | Constant output. |
| `("keep_one", n)` | Output depends only on input n. |
| `combine` | Cartesian product of the input distributions (min of outer product, normalized); refused above 10000 dims. |

### Attention, key-only / constant (`ConstAttentionPrimitives`)

| Primitive | Rendered op | Notes |
|---|---|---|
| `uniform_zeros` | "uniform selection" | |
| `only_bos` | `k==BOS` | Token-dim only. |
| `only_eos` | `k==EOS` | Token-dim only. |
| `only_sep` | `k==SEP` | Token-dim only. |
| `gradually_smaller` | "k is first" | Score `(k+1)/n`. |
| `gradually_bigger` | "k is last" | Score `(n-k)/n`. |

The labels on `gradually_*` look swapped: with a causal mask, ×1e4 on increasing scores selects the most recent key. Verify before trusting them.

### Attention, q×k (`AttentionPrimitives`)

| Primitive | Rendered op | Notes |
|---|---|---|
| `uniform_zeros` | "uniform selection" | |
| `to_bos` | `k==BOS` | Token-dim only. |
| `to_sep` | `k==SEP` | Token-dim only. |
| `diag` | `k==q` | |
| `second_diag` | `k==q-1` | |
| `third_diag` | printed `k==q-2` | Bug: the code builds offset 3. |
| `every_second` | `k%2==q%2==0` | |
| `every_third` | `k%3==q%3==0` | |
| `gradually_smaller` | "k is first" | |
| `gradually_bigger` | "k is last" | |

**Special primitive.** When q is token-dimensional, a second primitive can override the rows for `[sep, bos, eos, pad]`. It is printed as `special_op=(...)`. "Token-dimensional" means the path bottoms out at `wte` and passes only through `no_op`, `sharpen` or `harden` MLPs (`primitives_helpers.is_token_dim_activation`).

### Unembedding

- **Constant, for `vocab_bias`** (`ConstLogitsPrimitives`): `uniform_zeros`, `to_eos` (`out==EOS`). `to_bos` is defined but not in the candidate list.
- **Per input** (`LogitsPrimitives`): `uniform_zeros`, `to_eos`, `diag` (`inp==out`).

### Fallback

Rounded `replacement_matrix`, rendered as `op=\circled{x}`. It is a heatmap reference, so for plain text you must dump the matrix from the JSON yourself.

## 3. How `convert_to_code` renders code (`convert_config_to_code_qk_pruned`, `:367`)

**Cleanup first.** With `convert_to_primitives=True`, `remove_unnecessary_primitives` (`:17`) deletes interactions whose primitive is `uniform_zeros` (with no special primitive, or a `uniform_zeros` one) or whose replacement matrix is all zeros. It then prunes `v` and `mlp` inputs that no longer reach any reader.

**Per layer, per head:**
- One line per selector, numbered with a global counter:
  - `sN = select(q=<var>, k=<var>, op=(k==q))\t# layer L head H`
  - `sN = select(k=<var>, op=(k==BOS))` for key-only selectors
  - `op=\circled{c}` for rounded matrices
  - `op=(q==k)` as a placeholder when q or k comes from an unconverted MLP
  - `select(q=..,k=..)` with no op when not converting
- Then one aggregate per V input: `aN = aggregate(s=s1+s2, v=<var>)\t  # layer L head H`. If no selectors remain, it prints `s=[]`, meaning uniform attention.

**MLPs:**
- Split mode: `<prefix>_<var> = <op>(<var>)`, e.g. `is_1_exists_a1 = is_1_exists(a1)`, `hardened_token`, `erased_a2`, `is_pure_a1`, `diff_01_a1`, `new_a1 = element_wise_op(a1)` (unconverted). `no_op` emits nothing and aliases the variable.
- Non-split mode: `a1_x_token = Cartesian_product(a1, token)`, or the fallback `mN = mlp(a1+token)`. `keep_one` emits nothing and aliases.

**Unembedding:**
- `logitsI = project(inp=<var>, op=(inp==out))`, `project(inp=..., op=\circled{d})`, `proj_to_vocab(<var>)` (not converting), or `not_converted_proj_to_vocab(<var>)`.
- Bias: `logitsK = project(op=(out==EOS))` or `proj_to_vocab(bias)`. It is omitted if `uniform_zeros`.
- Last line: `prediction = softmax(logits1+\n\t\t\tlogits2)`.

**Base variables** are `token` (wte) and `pos` (wpe).

**Line counting.** `code` is a Python list, and one list element counts as one line even if it contains `\n` (the `special_op` continuation and the softmax line). The paper's code length is `len(code)` from the call without primitives (`streamlit_app/get_num_line_code.py:204`), normalized by `determine_total_line(n_layer, n_head, split_mlps)` (`:149`). `generate_code_file` adds `"{i+1}. "` prefixes.

**Heatmap letters.** `chr(count_heatmaps + ord('a'))`. The counter also increments for predefined primitives, so letters skip, and they run past `z` after 26.

**Demo output** from my stub run, with `split=True`, `exists` MLP, `diag` qk, rounded k-only and lm_head, and `uniform_zeros` bias:

```
1. s1 = select(q=token, k=token, op=(k==q))	# layer 0 head 0
2. s2 = select(k=pos, op=\circled{b})
3. a1 = aggregate(s=s1+s2, v=token) 	  # layer 0 head 0
4. is_1_exists_a1 = is_1_exists(a1) 	  # layer 0 mlp
5. logits1 = project(inp=is_1_exists_a1, op=\circled{c})
6. logits2 = project(inp=token, op=(inp==out))
7. prediction = softmax(logits1+\n\t\t\tlogits2)
```

**Constraints and bugs:**
- `get_code_line_given_predefined_primitives_with_ops` asserts `scaling_factor == 1e4` (`:314`).
- A qk item that kept `primitive: None` prints as `None(q=..., k=...)` (`:405-409`).
- `generate_code_file:1432` does `inp[inp.find("mlp"):] not in converted_mlp`, which raises TypeError if `converted_mlp` is None.

## 4. Device and portability

**Device handling:**
- `find_primitives_for_all_runs.py:26` defaults to `device="cuda:0"`; pass `--device cpu`.
- `run_convert_mlp.py:19` picks cuda or cpu automatically.
- Both call `torch.set_default_device(device)`, and primitive matrices are created on the default device and then `.to()`'d.
- `torch.cuda.empty_cache()` calls are guarded (`try_primitives.py:115`, `round_primitive.py:251`).
- All `torch.load` calls use `map_location`, and `generate_code_file` uses cpu.
- There are no bare `.cuda()` calls in scope.
- Use CPU, not MPS. `torch.linalg.pinv` (`convert_mlp.py:219`) on MPS is doubtful, and the code comments describe rank differences between machines.

**Cost on CPU** should be small for InterpBench (d_model 4, n_ctx 10). The bottleneck is Python overhead:
- Greedy: up to about 10×10 combinations per qk interaction, each scored on 10×120 sequences.
- Rounding: 3 λ × 2 stages × 2000 steps × batch 120.
- A final evaluation over 200×120 sequences, plus 300-dpi plot writing.

**Model class.** Everything assumes HF `GPT2LMHeadModel` internals:
- `transformer.wte/wpe/h[i].ln_1/ln_2/attn.c_attn/c_proj/mlp`, `ln_f`, and `lm_head`.
- `attn.split_size`, `num_heads`, `head_dim`, `scale_attn_weights`.
- `attn.bias`, the causal-mask buffer, used at `attention_primitives_hook.py:227` and `pruning_model.py:1049`.
- `attn_dropout` and `resid_dropout`.
- Conv1D layout: `c_attn.weight` is `[d_model, 3·d_model]` with columns `[Q|K|V]` and heads contiguous; `c_proj.weight` is `[n_heads·d_head, d_model]`.
- The `show_heatmap.get_QK_for_head`, `get_OV_for_head` and `get_LN_matrix_for_node` functions (`:21-70`) read these directly.
- InterpBench therefore has to be converted into a GPT-2 checkpoint, or these functions monkeypatched:
  - `c_attn.weight[:, h·dh:(h+1)·dh] = W_Q[h]`, with K at offset `embed_dim` and V at `2·embed_dim`.
  - `c_proj.weight[h·dh+i] = W_O[h,i]`.
  - `lm_head.weight = W_U.T`, with untied embeddings.
  - `activation_function="gelu"`; 84 of 86 cases use `gelu`, and 2 use `gelu_new` with `LNPre`.

**LayerNorm.** All the math assumes a "linear LN": `(x - mean)/sqrt(LN_var+eps)·γ`. This appears in `pruning_model.py:947` and in `get_LN_matrix_for_node`, which builds `mean_op @ diag(γ)/denom`.
- InterpBench has `normalization_type=None`, so the mean-centering is wrong. Patch to identity consistently in both pruning and post-processing.
- `primitives_helpers` imports `get_LN_matrix_for_node` by name, so patch both the `show_heatmap.` and `primitives_helpers.` attributes.

**Dimension mismatch.** GPT-2 requires `d_model == n_heads·d_head`. This fails for 9 of 86 InterpBench cases: 7, 29, 18, 21, 26, 20, 25, 35, 36 (e.g. case 7 is 17 vs 4×4). The fix is zero-padding the residual or head dimensions and rescaling W_Q by sqrt(d_head'/d_head), since GPT-2 divides by sqrt(head_dim).

**Biases.** In scope, `b_Q`, `b_K` and `b_V` are ignored; they are absorbed into learned `q_bias_term` and output-vertex constants. `b_U` has no home because GPT-2's `lm_head` has no bias, and `vocab_bias = output_vertex_oa @ W_ln @ W_U` can only express `b_U` if it lies in the row space of W_U. That is generally not the case with d_model=4 and d_vocab_out=11.

**Labels.** The CE path uses next-token shifting: `logits[:, :-1]` compared with `labels[:, 1:]` (`convert_mlp.py:157,258`; `try_primitives.py:67-79`; `round_primitive.py:169-185`). InterpBench predicts at the same position. Adapter: build `labels = [-100] + targets` and append one dummy input token whose `position_id` repeats the last one (the collator already pads `pos_ids` with `item[-1]`), so `n_ctx` is not exceeded.

## 5. Fragility for a new task such as InterpBench

**Tokenizer contract.** `dataset.tokenizer` is read in `convert_mlp.py:115` and `show_heatmap`. The tokenizer must provide:
- Valid integer `bos_token_id`, `sep_token_id`, `eos_token_id` and `pad_token_id`. They are used as list indices in `attention_primitives_hook.py:160-167` and `logits_primitives_hook.py:127-132`, and `None` breaks this. They are also used in masks such as `input_ids != pad/eos` (`show_heatmap.py:278`).
- `vocab`, a dict of name → id whose insertion order equals id order and whose length equals `model.config.vocab_size`. It is used for tick labels and in `get_num_dims`.
- `convert_ids_to_tokens`.

`customTokenizer` (`patching_data.py:16`) puts the 4 special tokens last. The MLP heuristics depend on that layout: `equal` uses `range(dim-4)`, `01balance`, `diff` and `ABbalance` key on dim == 6 or 8, and `diff` uses indices 0,1 or 2,3.

For InterpBench, which has a BOS token and no SEP or EOS (BOS position is still to be verified), add dummy unused token ids for SEP and EOS rather than aliasing them to PAD. Otherwise primitives like `k==SEP` or `out==EOS` will silently mean something else.

**Input/output vocabulary.** Code and plots assume a single shared vocabulary for input and output: the `diag` "inp==out" primitive, ticks from `tokenizer.vocab` on both axes, and `lm_head` output dim = `vocab_size`. InterpBench has `d_vocab_out != d_vocab` in 84 of 86 cases. A union vocabulary needs:
- Prefixed names (e.g. `in:3` and `out:3`); otherwise duplicate names collapse the dict.
- Dead rows that never win the argmax. Logits of 0 on dead rows can beat all-negative real logits.
- No output class id equal to `pad_token_id`, because `customCollator` maps `labels == pad_id` to -100.

**Regression cases.** 3 cases have `d_vocab_out == 1`. These are probably regression tasks (unconfirmed) and do not fit the argmax/CE or BCE match metrics.

**Dataset contract.** Items must be `(input_ids: list, pos_ids: list, labels: list)` as fresh mutable lists, because the collators call `.extend` in place. The dataset must expose a `.BCE` attribute, which is optional and defaults to CE. `try_primitives` and `base_learning_loop` iterate `for item in iterable_dataset` with no restart:
- With a finite dataset, `try_primitives` still divides by `num_test_step·batch_size` (`try_primitives.py:123`), so the metrics are silently deflated.
- Rounding silently trains on fewer steps.
- Use an infinite IterableDataset, or one with at least 240k items.

**Hard-coded task plumbing:**
- `task_name = model_name.split("-")[0]` together with `get_tokenizer_and_dataset_for_task` (registry in `patching_data.py`), at `run_convert_mlp.py:54,62` and `find_primitives_for_all_runs.py:86,99`.
- Length range `(0,150)` and `max_test_length=150`.
- Latex dicts keyed by task name.
- The `newprune-<task>-<arch>` directory parse.

**Known bugs on non-default paths:**
- `attention_primitives_hook.py:263-264` uses an undefined `repeats` when a V input is a Cartesian (`combine`) activation, so non-split MLPs can raise NameError.
- `primitives_helpers.get_num_dims` (`combine` branch) calls `.shape` on an int. It is unused by the pipeline.
- `third_diag` has the offset mismatch described in §2, and the `gradually_*` labels are suspect.
- Hook removal relies on `RemovableHandle.__getstate__()[0]` (`try_primitives.py:30`, `round_primitive.py:105`). That works on torch 2.6 but is a private API.

**What InterpBench will probably produce.** Positions are reachable only via `wpe`, and `is_token_dim_activation("wpe…")` returns False, so token-only primitives are never tried on positional paths. With d_model=4 and d_head=1, QK matrices are rank 1, so expect many `diag` failures and fallbacks to rounded `projection` matrices. Those render as `\circled{x}`, so dump `replacement_matrix` from the configs JSON to get readable text.

**Relevant files:**
- `/Users/nathanhittesdorf/Desktop/interpretability_research/external/decompiling_transformers/crasp/scripts/patching/{run_convert_mlp,convert_mlp,patching_utils,show_heatmap,find_primitives_for_all_runs,find_primitives,try_primitives,primitives_search,primitives_for_coefficients,primitives_helpers,round_primitive,attention_primitives_hook,logits_primitives_hook,convert_to_code,get_programs_and_heatmaps,pruning_model,patching_data,train_new_models}.py`
- `/Users/nathanhittesdorf/Desktop/interpretability_research/external/decompiling_transformers/crasp/scripts/patching/good_models.json`
- `/Users/nathanhittesdorf/Desktop/interpretability_research/external/decompiling_transformers/crasp/scripts/patching/streamlit_app/get_num_line_code.py`
- Stub demo: `/private/tmp/claude-501/-Users-nathanhittesdorf-Desktop-interpretability-research/70f7dc83-11b9-4d30-afff-4ba4f5696cbf/scratchpad/demo_code.py`