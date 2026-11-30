# Causal-pruning stage of "Decompiling Transformers to RASP": how to run it locally on InterpBench models

All paths are relative to `decompiling_transformers/crasp/scripts/patching/` unless stated otherwise. I only read code; nothing was modified or installed.

## 0. Summary for the adapter author

- **One run:** `patching.py` is a single-config, single-process trainer. Its only CLI argument is `--config_path` (a YAML file). It does not import `my_paths.py` and needs no HTCondor, so it can run locally as is.
- **Coefficient search:** `delineate_curve_for_model.py` is a polling loop around `condor_q` and `condor_submit`. Its search logic is about 60 lines of pure Python (`determine_coef`, `determine_current_coef`, `pareto_frontier`, `sample_frontier_existing`) and is easy to lift into a `ProcessPoolExecutor` driver.
- **Model class:** the pipeline is hard-wired to HF `GPT2LMHeadModel`. It uses forward hooks on its submodules plus a hand-written attention forward in stage 3. InterpBench TransformerLens (TL) models must be converted to GPT2 weights, and the code needs four runtime monkeypatches. No file has to be edited:
  1. Make LayerNorm and the linearized LN an identity.
  2. Use an unembedding with a bias and a separate `d_vocab_out`.
  3. Provide a task/tokenizer/dataset dispatcher for the new tasks.
  4. Optionally choose the device.
- **Environment blocker:** the system Python has `transformers 4.49.0` with `huggingface_hub 1.23.0`, and `import transformers` fails with "huggingface-hub>=0.26.0,<1.0 is required". A separate venv is needed. The saved models were made with `transformers 4.52.4`; torch 2.6.0 is installed and MPS is available.

---

## 1. Running one pruning run locally

### Command

```
cd decompiling_transformers/crasp/scripts/patching      # imports are flat (from patching_utils import ...)
python patching.py --config_path /abs/path/exp000/config.yaml
```

- `--config_path` is the only argument (`patching.py:23-25`). The default `config/patching.yaml` does not exist in the repo.
- Everything else comes from the YAML file. For the adapter, use a wrapper script (`import patching; <monkeypatches>; patching.run(["--config_path", p], standalone_mode=False)`) rather than calling `patching.py` directly.

### YAML keys read by `patching.py`

Defaults are from `base_config` at `delineate_curve_for_model.py:32-34`.

| key | meaning | default in delineate |
|---|---|---|
| `device` | `"cuda"` is used only if available, otherwise CPU (`:29`) | `cuda` |
| `seed` | `set_seed` is called at start and at every stage (`:30,:85`) | 0 |
| `output_dir`, `exp_name` | results go to `output_dir/exp_name/` | series dir / `expNNN` |
| `path_to_saved_model`, `model_name` | `GPT2LMHeadModel.from_pretrained(path/model_name)`, loaded twice: one copy is hooked, `orig_model` is the reference (`:42-46`) | from `my_paths` |
| `model_name` | the task is `model_name.split("-")[0]` (`:48`) | e.g. `count-@1l4h256d4lr01drop` |
| `length_range`, `max_test_length`, `period_for_data` | passed to the dataset factory (`:49`); the whole `config_dict` is passed as `other_config` | `[0,150]`, 150, 3 |
| `start_stage`, `end_stage` | 1-indexed and inclusive; converted with `range(start-1, end)` (`:66-69`). Legacy fallback: `use_full_paths_as_subspaces` + `prune_components_inside_kq_product` | delineate always runs one stage per job |
| `input_exp_path` | required if `start_stage > 1`. Loads `oa_vecs.pt` and `output.json[result_patching_config_global_iteration_{start-2}]` (`:73-82`) | parent exp dir |
| `sparsity_coef{0,1,2}_for_pruning` | λ for stages 1/2/3 | searched |
| `training_steps{0,1,2}_for_pruning` | minimum "settled" steps; see the stopping rule below | 1000 / 500 / 500 |
| `split_mlps` | stage 2: split each MLP per input path (`:132-140`) | True |
| `linear_LN` (optional) | stage 1 only: linearized LN (LLNA) or real LN (`:93`) | True; False in the "zero stage" |
| `init_sample_param` (optional) | multiplies the initial mask logits (all initialized to 1) | 10 (zero stage), 8 afterwards |
| `lr_sampler_for_pruning` | AdamW on mask logits, betas (0.9, 0.995), grad clip 5 (`:260,:327`) | 0.1 |
| `lr_oa_for_pruning` | input ablation vectors (stages 1-2) or q-bias (stage 3) | 0.002 |
| `lr_LN_var_for_pruning` | learned log-variance per receiver | 0.1 |
| `lr_MLP_for_pruning` | new per-path MLPs (`split_mlps`) | 0.001 |
| `batch_size_for_pruning`, `num_repeat_for_pruning` | batch = `bs/n_rep` unique inputs, each repeated `n_rep` times with independently sampled masks; must divide evenly (`:278-281`) | 120, 12 |
| `baseline_loss` (optional) | early-stop threshold on KL | unigram-baseline KL |

Keys in `base_config` that `patching.py` ignores: `find_graph_method`, `num_iterations`, `prune_inputs_to_mlps_and_lm_head`, `train_new_attn_heads`, `find_*primitives`.

Hard-coded values: output-vector pretraining of 500 steps at batch size 64 (stages 2-3, `:187-188`), log interval 50, 200 test batches, hard cap of 5000 training steps (`:361`).

### Outputs in `output_dir/exp_name/`

- `args.json`: a dump of the config (`:34-36`).
- `logs.txt`: everything logged, also echoed to stdout (`patching_utils.get_logging_function`).
- `oa_vecs.pt`: `torch.save` of the whole `OptimalAblationVectors` or `OptimalQueryBiasVectors` module, pickled. Load it with `weights_only=False`. It includes the `MLPs` ModuleDict when MLPs are split.
- `output.json` (`:443-451`), with these keys:
  - `result_patching_performance_global_iteration_{i}` → `{acc_match, acc_task, task_loss, kl_div, num_edges, coef}`
  - `result_patching_config_global_iteration_{i}` → the pruned graph config. JSON turns int keys into strings (`restore_int_keys` reverses this) and `qk` tuples into lists.
  - top-level `acc_match`, `acc_task`, `kl_div`, `task_loss` for the last stage.
  - When `start_stage > 1`, the parent's `output.json` is loaded first, so the earlier stages' entries are carried forward.
- Delineate also writes `config.yaml`, `submit.sub` and `logs/*.err` into each exp dir. Completion is detected by the `.err` file existing (`:370`). Downstream scripts such as `streamlit_app/get_num_line_code.py` read `config.yaml` (`split_mlps`, `linear_LN`), so the local runner should write a `config.yaml` there as well.

### Graph config format

From `get_full_possible_config_for_pruning`, `patching_helper_functions.py:35-57`:

```
{layer:int: {"q":{head:[src...]}, "k":{...}, "v":{...}, "mlp":[src...]}, ..., "lm_head":[src...]}
```

- Sources are `"wte"`, `"wpe"`, `"attn_output-{l}-{h}"` (l < layer; for MLPs l ≤ layer) and `"mlp-{l}"`.
- After stage 2, sources become path strings such as `attn_output-1-0-attn_output-0-0-wte` and `mlp-0-wte`.
- After stage 3, `q` is deleted and `qk: {head: [(q_path, k_path), ...]}` is added. `k: {head:[k_path]}` stays and stands for the "query bias × key" terms.

---

## 2. The three stages (`pruning_model.py`)

### Shared machinery: masks

- **Parameterization:** one logit θ per edge (`MaskSampler.sample_params`, `:74`), initialized to 1 × `init_sample_param`.
- **Training sample** (`sample_masks`, `:87-101`): p = σ(θ), u ~ U(0,1), w = p(1−p) (detached), and `mask = clamp((p−u)/w + 0.5, 0, 1)`. This is a windowed straight-through relaxed Bernoulli, with the gradient rescaled by `bz/n_fractional`.
- **Binary mask at test time:** θ > 0 (`sample_binary_masks`, `:190`).
- **Dangling-edge removal:** `prune_dangling_edges` does forward reachability from `wte`/`wpe` and backward reachability from `lm_head`, and zeroes edges into or out of dead nodes (`:104-180`; the full-paths variant is at `:445-560`; the QK stage has no-op dangling removal, `:851`).
- **Penalty:** `Σσ(θ)` (`get_penalty`, `:182`). This is an expected-L0 penalty with no node term; γ = 0 is hard-coded at `patching.py:277`.

### Shared machinery: optimal ablation (Li & Janson 2024)

Every receiver input is rebuilt as `Σ_src [m·act_src + (1−m)·oa_in[src]] + oa_out[receiver]` (for example `c_attn_hook`, `:318-329`).

- `input_vertex_oa[src]` is shape `[n_src, d_model]`. Its gradient flows only where m < 0.001: the second term detaches when m ≥ 0.001.
- `output_vertex_oa[receiver]` absorbs biases. In stage 1 it is initialized with the sum of earlier layers' `c_proj` biases (`patching.py:114-123`), because per-head outputs are computed from `c_proj.weight` only (`save_activation_hook`, `:299`).
- `LN_var[receiver]` is a learned log-variance used by the linearized LN: `(x − mean(x)) / sqrt(exp(LN_var) + eps) * γ (+ β)` (`linear_layer_norm`, `:284`). It is initialized from the real model's mean LN-input variance over 10 batches of 64 (`capture_LN_var`, `:1338-1377`).

### Objective

- Non-BCE tasks: `KL(log_softmax(pruned) ‖ log_softmax(orig))` on positions where `labels[:,1:] != -100`, with shifted logits `logits[:, :-1]` (`patching.py:299-304`).
- BCE tasks: BCE against σ(orig logits).
- Total loss: `loss = KL + λ·Σσ(θ)` (`:319`).

### Stopping rule

- `count_down` starts at `num_steps`. At every 50-step log, if any θ lies in (−1, 1), it resets to `num_steps+1` (`:353-354`). In effect: train until every logit has been saturated outside ±1 for `num_steps` steps.
- Hard cap: 5000 steps.
- Abort if max θ < −2 (everything pruned), or if mean KL > `baseline_loss` for 3 consecutive logs, i.e. 150 steps (`:341-349`).

### Testing (`:366-423`)

- 200 batches × `batch_size` (24,000 sequences by default) with binary masks.
- `acc_match` = fraction of sequences whose argmax equals the original model's at every unmasked position.
- `acc_task` = the same comparison against the labels.
- `num_edges` = number of mask entries equal to 1 after dangling removal.
- `convert_mask_to_config_` then prunes the config.

### Stage 1 (iteration 0): components

- Classes: `MaskSampler` + `PruningModelWithHooks` (`:220-392`).
- Edges run from each source node to each head's q, k and v input, to each `mlp` input and to `lm_head`.
- Hooks:
  - `wte`/`wpe` forward hooks cache embeddings.
  - The `attn.c_attn` forward hook replaces the qkv projection output. Each head gets its own masked residual sum through LN, then the per-head slice of `c_attn.weight` is applied, plus the full `c_attn.bias` (`:309-343`).
  - The `attn.c_proj` hook caches per-head outputs.
  - The `mlp` hook replaces the MLP input with the masked sum and runs the original MLP.
  - The `lm_head` hook does the same for the unembedding.
- The real residual stream is effectively ignored: every reader rebuilds its input from `self.activations`.
- `linear_LN=False` uses the real `ln_1`/`ln_2`/`ln_f` modules; only stage 1 has this switch.

### Conversion 1 → 2

`convert_config_fullpaths_` (`:1141`), or `convert_config_fullpaths_incl_mlp_` when `split_mlps` is set (`:1182`). Each `attn_output-l-h` source expands into one source per surviving v-input path of that head. With `split_mlps`, each `mlp-l` also expands per surviving MLP input path.

### Stage 2 (iteration 1): full paths

- Classes: `MaskSamplerFullPaths` (θ reset to ones × `init_sample_param`) + `PruningModelWithHooksFullPaths` (`:570-812`).
- The `attn_pre_hook` re-runs `module.forward(hidden)` once for each index i of v-paths, up to the maximum over heads. On run i, head h's value input is only its i-th v path, with no LN bias and the v-bias zeroed (`:714-742`). The cost therefore grows with path count.
- With `split_mlps`, each (layer, input path) gets a new `GPT2MLP(n_inner, config)`. These are randomly initialized (`OptimalAblationVectors`, `:215-217`), not copied from the original MLP, and are trained with `lr_MLP`.
- The LN is always linearized here, with no switch (`:710, 725, 765, 782, 804`).
- Before the main loop, `output_vertex_oa` (and the MLPs) are pretrained for 500 steps on KL with no sparsity (`patching.py:185-256`).
- LN_var for the new receivers is copied from the stage-1 values (`patching.py:144-152`).

### Conversion 2 → 3

`convert_full_paths_config_to_prune_inside_kq_config_` (`:1226`): `qk[head]` = Cartesian product of the head's q paths and k paths; `q` is deleted.

### Stage 3 (iteration 2): QK products

- Classes: `MaskSamplerForQK` (one θ per (q path, k path) product plus one per k path) + `PruningModelWithHooksForQK` (`:877-1138`).
- `attention_forward` (`:981-1078`) recomputes the attention logits as a masked sum of products `(LN(q_path)·W_Q^h)(LN(k_path)·W_K^h)ᵀ`, plus masked terms `q_bias[(layer,head,k_path)]·K`. The q-bias is initialized to zeros and learned, not taken from `b_Q`. The key bias is dropped, which is fine because it shifts each softmax row by a constant.
- It applies the `module.bias` causal mask and softmax, with no attention dropout.
- The source activations are not masked in this stage.
- After testing, `remove_other_edges_after_QK_pruning_` removes v paths and MLPs that no longer feed anything (`:1280`).
- Before training, `output_vertex_oa` and `q_bias_term` are pretrained for 500 steps.

---

## 3. Coefficient search in `delineate_curve_for_model.py`

CLI options (`:326-334`): `--model_name`, `--num_thread 8` (maximum concurrent jobs), `--series_label`, `--granularity 10`, `--max_num_per_round 20`, `--ssh_command True`, `--split_mlp True`. It creates `output_dir/newprune-{model_name}-{MMDD_HHMM}[-label]/` and must not overwrite an existing directory (`:343`).

### Step 1: baseline

`get_baseline_loss_acc` (`:76-169`) trains a unigram table (`BaselineModel`, `[V, V]`) for 5000 steps at batch size 32 and lr 3e-3 to imitate the original model. It returns `(KL, acc_match)` over 2000 batches. Results for the paper's models are in the `cached_results` dict, keyed by `model_name`. `baseline_loss` becomes the early-stop threshold for every run.

### Step 2: "zero stage" (diagnostic only)

- Settings: `linear_LN=False`, `init_sample_param=10`, stage 1 only.
- The first 4 coefficients come from `init_coefs = [-1e-6, 1e-4, 1e-3, 1e-5, 1e-2, 1e-6, 1e-7, 3e-4, 3e-5]`. After that, `determine_current_coef(results, 0.9)` is used.
- It stops after 20 results.
- The results are only used to print the minimum edge count at acc > 0.9 (`:431-435`). For LN-free models it is the same as stage 1, so skip it.

### Step 3: stage 1 (`init_sample_param=8`, LLNA on)

- Accuracy bins: `acc_centers = round(linspace(baseline_acc, 1.0, granularity), 3)`. Each finished run goes into the nearest bin (`insert_into_dict_`).
- `determine_coef` (`:182-244`):
  - Pick a random empty bin.
  - `coef_high` = min coefficient among runs in lower-accuracy bins; `coef_low` = max coefficient among higher-accuracy bins.
  - The candidate is `sqrt(low·high)` when both are positive, `-sqrt(...)` when both are negative, or the arithmetic mean when signs differ. With only one side present, use ÷5 or ×5.
  - Collision avoidance: while the candidate is within a factor 1.2 of a coefficient already tried, scale it by 1/1.2 (if ≥ 1e-2), by 1.2 (if negative), or randomly either way.
  - It returns `"complete"` when every bin is filled.
- The first 4 jobs always use `init_coefs[:4]`.
- Stop after `max_num_per_round=20` submissions or when all bins are filled.
- The outer loop over `init_sample_param in [8]` runs once.
- Abort the model if no run has acc ≥ 0.7, or if the fewest edges at acc ≥ 0.7 is more than 50 (`:526-536`).

### Step 4: frontier selection

`pareto_frontier` sorts by (edges ascending, −acc) and keeps points with strictly increasing accuracy. `sample_frontier_existing(frontier, granularity)` then takes up to 10 points spread evenly by arc length in raw (acc, num_edges) space. Edge counts dominate that distance because the axes are not normalized.

### Step 5: stage 2 (`:549-640`)

- For each selected stage-1 run (keyed by its accuracy `prev_acc`):
  - Threshold = `baseline + 0.9·(prev_acc − baseline)`.
  - The first try uses `coef1 = coef0` of the parent.
  - After that, `determine_current_coef`: the geometric mean between the largest coefficient that stayed above the threshold and the smallest that fell below it, or ×5 / ÷5 if one side is missing.
- At most `ceil(20 / n_bins)` runs per bin (2 for 10 bins).
- Bins are processed round-robin through a deque. A bin is re-queued only after one of its results comes back.
- Child config: `input_exp_path = parent`, `start_stage = end_stage = 2`.

### Step 6: stage 3 (`:642-743`)

Identical to stage 2, applied to the Pareto frontier of all stage-2 results. The first coefficient is `coef2 = coef1`, and `start_stage = end_stage = 3`.

### Totals and local replication

That comes to about 20 + 20 + 20 runs per model (plus 20 for the zero stage, which can be skipped).

To replicate locally, replace the `condor_q` / `condor_submit` / `.err` polling with `concurrent.futures.ProcessPoolExecutor(max_workers=6-8)`:
- Submit one subprocess per config.
- In `as_completed`, apply the same bookkeeping functions, imported directly. They have no cluster dependencies.
- Note the asynchronous semantics: a new coefficient is chosen whenever a slot frees up, based on the results so far. Reproduce this with `wait(FIRST_COMPLETED)`.
- Importing `delineate_curve_for_model` pulls in `streamlit_app.my_paths`, which does not exist in the repo. Either copy the four functions, or create a stub `my_paths` module that defines `SUBMIT_HOST, CONDA_PATH, CONDA_ENV, REMOTE_SCRIPT_PATH, output_dir, HISTORY_FILE, RUNNING_EXPERIMENTS_FILE, path_to_saved_model, CACHE_DIR, USER_NAME, SUBMIT_REQUIREMENTS, UNIVERSE` on the path.

---

## 4. Device handling

- `patching.py:29`: `cuda` if `config["device"]=="cuda"` and CUDA is available, otherwise CPU. There is no MPS branch.
- `delineate_curve_for_model.py:81` uses the same logic.
- The Condor submit file requests a GPU (`:63`); this is irrelevant locally.
- The rest of the code follows the device: `torch.histogram` is done on `.cpu()` (`patching.py:338`), and `prune_dangling_edges` uses `with torch.device(masks.device)`. Nothing else hard-codes CUDA in the pruning path.
- **Recommendation: CPU.** Running on CPU needs no code change: `device: cpu` or any value other than `cuda`. The models are tiny (d_model 4, n_ctx 10, batch 120), and Python-loop hook overhead dominates, so MPS kernel-launch latency would probably be slower. Run 6-8 processes in parallel with `torch.set_num_threads(1)` set in the wrapper.
- For MPS you would need to override `patching.torch.device` or the line-29 logic through the wrapper; this is untested.
- **Timing (my estimate, not measured):** stage 1 with about 140 edges for 2 layers × 4 heads should take minutes per run. Stage 2 cost grows with the number of v paths and split-MLP paths.

---

## 5. Model-class assumptions, LN/LLNA, MLPs and metrics

### HF GPT2 is assumed throughout

The code does not reimplement the forward pass from weights, except for stage-3 attention. It hooks the live HF modules. Attributes it uses:

- `model.transformer.{wte, wpe, drop, ln_f, h[i].ln_1, h[i].ln_2, h[i].attn.{c_attn, c_proj, num_heads, head_dim, split_size, scale_attn_weights, bias(causal buffer), resid_dropout}, h[i].mlp}`
- `model.lm_head`
- `model.config.{hidden_size, n_inner, vocab_size, max_position_embeddings, activation_function}`
- Weight layouts: `c_attn.weight` is a Conv1D `[d_model, 3·d_model]` with heads contiguous inside each of the q/k/v blocks; `c_proj.weight` is viewed as `[n_heads, head_dim, d_model]`.
- Head count must satisfy `head_dim = d_model / n_heads`, enforced by HF.
- The stage-2 pre-hook re-invokes `attn.forward(hidden_states)` with positional arguments only (`with_kwargs=False`). This works with 4.49; check it with whichever transformers version the venv ends up using.

### TL → GPT2 weight mapping (to write; `n_head = 4` for all cases)

| GPT2 parameter | TL source |
|---|---|
| `wte` | `W_E [d_vocab, d_model]` |
| `wpe` | `W_pos [n_ctx, d_model]` |
| `c_attn.weight[:, 0:D]` | `W_Q.permute(1,0,2).reshape(D, H·dh)` |
| `c_attn.weight[:, D:2D]` | `W_K`, same reshape |
| `c_attn.weight[:, 2D:3D]` | `W_V`, same reshape |
| `c_attn.bias` | `cat(b_Q.flatten(), b_K.flatten(), b_V.flatten())` |
| `c_proj.weight`, `c_proj.bias` | `W_O.reshape(H·dh, D)`, `b_O` |
| `mlp.c_fc.weight` / `bias` | `W_in [D, d_mlp]`, `b_in` |
| `mlp.c_proj.weight` / `bias` | `W_out [d_mlp, D]`, `b_out` |

GPT2Config settings: `n_inner=d_mlp`, `activation_function="gelu"` (TL `gelu` is exact `F.gelu`, which matches HF `"gelu"`; the 2 `gelu_new` cases need `"gelu_new"`), all pdrop = 0, `scale_attn_weights=True` (`sqrt(head_dim)` equals TL `sqrt(d_head)` when `dh = D/H`).

After conversion, assert that logits match the TL model to about 1e-5.

### Incompatibilities and workarounds (all doable from a wrapper)

**(a) No LayerNorm (84 of 86 cases).**
- Stage 1 with `linear_LN=False` calls the real `ln_*` modules, so replacing them with `nn.Identity()` is exact there.
- Stages 2 and 3 always call `linear_layer_norm`, which mean-centers and divides by `sqrt(exp(LN_var)+eps)`. That is not the identity. Monkeypatch `PruningModelWithHooks.linear_layer_norm`, `PruningModelWithHooksFullPaths.linear_layer_norm` and `PruningModelWithHooksForQK.linear_layer_norm` to `lambda self, m, x, s, bias=True/False: x`. `LN_var` then becomes an unused parameter.
- `capture_LN_var` works with Identity modules (forward hooks on Identity are fine).
- LLNA is then exact by construction. The 2 `LNPre` cases map directly onto HF LN with γ = 1 and β = 0, and need no patch.

**(b) Unembedding.**
- HF `lm_head` is a tied, bias-free `Linear(D, vocab_size)`. InterpBench has `W_U [D, d_vocab_out]` and `b_U`, and `b_U` cannot be folded into the d_model ablation vectors.
- In the loader, set `tie_word_embeddings=False` and replace with `model.lm_head = nn.Linear(D, d_vocab_out, bias=True)`. Hooks are registered on `model.lm_head` after loading, so the replacement must happen in the loader.
- `patching.py` calls `GPT2LMHeadModel.from_pretrained` itself (`:42, :45`), so set `patching.GPT2LMHeadModel = <class with a from_pretrained that builds from TL>`. Do the same in `delineate_curve_for_model` if its baseline is reused.

**(c) d_head·n_heads ≠ d_model (9 cases: 7, 18, 20, 21, 25, 26, 29, 35, 36).**
- Without LN, zero-padding the residual (and/or head) dimensions is exact.
- Rescale `W_Q` by `sqrt(new_dh / old_dh)` to keep the attention scale the same.
- This is untested.

**(d) Bidirectional attention (21 cases).**
- HF GPT2 is causal. Load with `attn_implementation="eager"`, because the SDPA path uses `is_causal=True` and ignores the buffer.
- Set each `attn.bias` buffer to all-True. Stage 3's custom forward also reads `module.bias` (`:1049`), so it will follow.

**(e) Regression (`d_vocab_out == 1`: cases 3, 4, 39).** KL over a softmax of one logit is identically 0, so the objective is degenerate. Skip these unless the loss is replaced.

**(f) Next-token shift.**
- Every metric uses `logits[:, :-1]` against `labels[:, 1:]`, so the label for the output at position t sits at `label[t+1]` and the final position's output is always dropped.
- InterpBench produces outputs at the same position as the input. Workarounds:
  - Emit `label[t+1] = y_t` and append one dummy input token at position `n_ctx`, giving `n_positions = n_ctx + 1` with an extra zero `wpe` row. Under causal attention it cannot affect earlier positions.
  - For bidirectional models, also mask the dummy token's key column in `attn.bias`.
- The BOS output (label index 1) should be set to the pad value so it is ignored.

**(g) The 50257-vocab cases (2, likely IOI-like).** They have n_ctx 1024; skip them for a laptop.

### MLP handling (`split_mlps`)

- With `False`, stages 2 and 3 run the original MLP on a masked sum of its input paths. It is one node, `mlp-l`.
- With `True`, each (layer, input path) gets its own freshly initialized `GPT2MLP`, trained to imitate. This adds the ×2 path blow-up in `convert_config_fullpaths_incl_mlp_`.
- README advice: if the highest match accuracy collapses in stage 2, rerun with `--split_mlp False`.
- Turning MLPs into primitives is a later step (`run_convert_mlp.py` → `converted_mlp.pt`) and is outside pruning.

### Metrics

- **Match accuracy:** see §2, Testing (`patching.py:385-396`). A sequence counts only if every position matches.
- **Lines of code:** not computed in pruning. `streamlit_app/get_num_line_code.py`:
  - computes `len(code)` from `convert_to_code.convert_config_to_code_qk_pruned(final_stage3_config, split_mlps, converted_mlp)`;
  - so it needs `converted_mlp.pt` in the exp dir;
  - normalizes by `determine_total_line(n_layer, n_head, split_mlps)`;
  - parses the architecture from the series name with the regex `(\d+)l(\d+)h(\d+)d([34])lr(0[01])drop` applied to `series_name.split("-")[2]`;
  - only plots series whose LLNA (stage-1) accuracy is at least 0.9;
  - also imports `my_paths`.
- **Edge count** in `output.json` is the pruning-stage proxy.

---

## 6. Hard-coded task assumptions a new task must satisfy

1. **Task dispatch.** The task is `model_name.split("-")[0]`.
   - `get_tokenizer_for_task` / `get_dataset_for_task` (`patching_data.py:538-615`) recognize `bin_majority, majority, bin_majority_interleave, unique_copy, sort, unique_reverse, unique_bigram_copy, count, repeat_copy, parity, addition`.
   - Anything else goes to `FormalLangDataset`, whose regexes (tomita, Dn, aastar, …) raise `NotImplementedError` otherwise.
   - `patching.py` binds the factory by name, so monkeypatch `patching.get_tokenizer_and_dataset_for_task = my_factory(task, length_range, max_test_length, cfg) -> (tokenizer, dataset)`.
   - Use a task name with no `-`. For LoC-script compatibility, name the model something like `ib52-@2l4h4d3lr00drop`, a dummy that satisfies the regex.
2. **Tokenizer object** needs:
   - `.vocab`, which is logged (`patching.py:51`);
   - `.pad_token_id`, used by the collator;
   - `.eos_token_id`, used by `capture_LN_var` ignore-ids and the BCE masks;
   - `__len__`, used only by the baseline model.
3. **Dataset.**
   - It must be an infinite `IterableDataset`. The loops run until a step count, and test accuracy divides by `200·batch_size` regardless of how many samples there were.
   - It yields `(input_ids: list[int], pos_ids: list[int], label: list[int])` as mutable lists, because `customCollator` extends them in place.
   - `customCollator` (`train_new_models.py:23-40`):
     - pads `input_ids` with `pad_id`, so `pad_id` must be a valid embedding index if padding ever happens;
     - turns `labels == pad_id` into −100, so `pad_id` must not equal any real target class;
     - pads `pos_ids` by repeating the last value.
   - Simplest approach: emit fixed-length sequences (no padding) and set `pad_token_id = eos_token_id` to a value outside the label range, such as −1 or `d_vocab_out`.
   - If `dataset.BCE` is truthy, the BCE path and `customBCECollator` are used, with labels shaped `[seq, vocab]` multi-hot. Do not set it.
   - `position_ids` are passed explicitly; use `0..n-1`.
4. **Fixed graph layout.**
   - Exactly the source names `wte`/`wpe` and an `lm_head` receiver.
   - `len(config) - 1` is taken as the layer count (`MaskSampler`, `:81`).
   - A stage-3 run needs a parent that completed stage 2, and `split_mlps` is inferred from `hasattr(oa_vecs, "MLPs")`.
5. **Baseline.** `get_baseline_loss_acc` trains a `[len(tokenizer), len(tokenizer)]` unigram table, which assumes the output vocab equals the input vocab. With `d_vocab_out ≠ d_vocab`, size it as `[d_vocab, d_vocab_out]` in your own port.

### Open questions

- Which InterpBench data generator to use for inputs and labels (this belongs to the InterpBench-side investigation).
- Whether InterpBench samples have variable length; the metadata lists `min_seq_len` 4 and `max_seq_len` 10. If they do, a custom collator or fixed-length padding with valid ids is needed.
- Actual runtime of stage 2 on a laptop.
- Whether the d_model-padding trick and the bidirectional mask override pass a logit-equivalence check. Verify both before pruning.