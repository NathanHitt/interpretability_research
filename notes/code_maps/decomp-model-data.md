# Adapter report: running the RASP decompiler's causal-pruning pipeline on InterpBench SIIT models (model and data interface)

**Bottom line:**
- The decompiler only accepts an HF `GPT2LMHeadModel`, and every pruning hook assumes GPT2 module names and LayerNorm in the forward pass.
- InterpBench models (no LN, separate unembedding vocab with a bias, per-position labels, possibly `d_head*n_heads != d_model`) can be converted **exactly**. This takes:
  1. Padding the residual stream so it always has zero mean.
  2. Swapping each LayerNorm for an identity module that keeps the `weight/bias/eps` attributes.
  3. A biased `lm_head`.
  4. A shifted, next-token-style label layout.
  5. Monkeypatching the model loader and task registry from a driver script, so no repo files need editing.
- **Out of scope as-is:**
  - The 21 bidirectional cases. Causal masking is hard-coded at `pruning_model.py:1047-1054`, and GPT2 is causal.
  - The 3 regression cases with `d_vocab_out == 1` (cases 3, 4, 39). The pipeline only does argmax matching and KL over a softmax.
  - The two `ioi*` cases (LNPre, GPT-2 vocab of 50257).
- That leaves 62 causal categorical models.

All paths below are relative to `/Users/nathanhittesdorf/Desktop/interpretability_research/external/decompiling_transformers/crasp/scripts/patching/` unless stated otherwise.

---

## 0. Environment problems found (read-only check)

- System python3.12 has `torch 2.6.0`, `safetensors`, `click`, `PyYAML` and `transformers 4.49.0`.
- **`import transformers` fails**: it needs `huggingface-hub>=0.26,<1.0` but `huggingface-hub==1.23.0` is installed. This has to be fixed (in a venv) before anything runs.
- `transformer_lens` is not installed. That is fine for the weights:
  - `hf/<case>/ll_model.pth` is a plain `OrderedDict` of tensors and loads with `torch.load(..., weights_only=True)`. I checked case 2.
  - Configs are available as JSON in `hf/benchmark_metadata.json` → `cases[i].transformer_cfg`, so `ll_model_cfg.pkl` (a pickled TL config object) is not needed.
- The saved decompiler models were written with transformers 4.52.4 / 4.57.1, but we will build our own model objects in memory anyway.
- `patching.py:29`: `device: cuda` falls back to CPU automatically. `delineate_curve_for_model.py` is built around HTCondor submit files (`request_gpus = 1`) and has to be replaced by a local loop that calls `patching.run`.

## 1. Model class

- **Class: stock HF `GPT2LMHeadModel`.** Training builds `GPT2Config(vocab_size=len(tokenizer), n_positions, n_embd, n_layer, n_head, bos/eos/pad ids, *_pdrop=dropout)` at `train_new_models_search.py:120-136`. Every pipeline stage reloads it with `GPT2LMHeadModel.from_pretrained(path_to_saved_model/model_name)`:
  - `patching.py:42,45`
  - `delineate_curve_for_model.py:97`
  - `convert_to_code.py:166`
  - also imported in `convert_mlp.py`.
- BCE (formal-language) models are saved as `GPT2BCELMHeadModel` (`train_new_models.py:84`). It differs only in its loss; `patching.py` still loads them as `GPT2LMHeadModel`.
- **Saved folder format**, e.g. `share/saved_models/sort-@1l1h256d3lr01drop/`:
  - `config.json`, `generation_config.json`, `model.safetensors`, `training_args.bin`, `acc.txt`.
  - `acc.txt` holds `eval_len0-50_acc / 51-100 / 101-150`.
  - `config.json` for sort: `activation_function: gelu_new`, `n_embd 256`, `n_head 1`, `n_layer 1`, `n_positions 303`, `vocab_size 154`, `bos 150`, `eos 152`, `pad 153`, `layer_norm_epsilon 1e-5`, `*_pdrop 0.1`, `scale_attn_weights true`, `n_inner null` (= 4·d).
  - count: `n_head 4`, `n_positions 155`, same vocab.
  - `bce_tomita1`: `vocab 6`, `n_positions 152`, `pdrop 0`.
- **Task name comes from the folder name**: `task_name = model_name.split("-")[0]` (`patching.py:48`, `delineate:84`). `convert_to_code.py:167` does `task_name, arch_name = model_name.split("-")`, so the name needs **exactly one `-`**.
- **LayerNorm is present** (`ln_1`, `ln_2`, `ln_f`; `nn.LayerNorm`, eps 1e-5) and is never removed. The pruning code uses it in two ways:
  - Stage 1: `linear_LN=False` uses the real `ln_*` module (`pruning_model.py:335,362,385`). `linear_LN=True` uses `linear_layer_norm`.
  - Stages 2 and 3 **always** use `linear_layer_norm` (`pruning_model.py:637-641, 947-951`): `(x - x.mean(-1)) / sqrt(exp(LN_var) + module.eps) * module.weight [+ module.bias]`. It reads `module.eps`, `module.weight` and `module.bias`.
  - `LN_var` is a learned per-vertex scalar. With `linear_LN=False` it is initialised to 0 (`patching.py:98`, `.log()` only applied if `linear_LN`) and trained at `lr_LN_var_for_pruning` (`patching.py:263,269`).
  - `show_heatmap.py:45-70` builds `W_ln = (I - 11ᵀ/d) diag(ln.weight) / sqrt(exp(LN_var) + eps)`.
  - `capture_LN_var` (`pruning_model.py:1339`) hooks the `ln_*` inputs; it only runs if `linear_LN=True`.
  - `delineate_curve_for_model.py:396` sets `linear_LN=False`.
- **Positional embeddings:** learned absolute `wpe` (`n_positions` rows). `position_ids` are always passed explicitly. In stage 3 the one-hot pos variable uses `num_classes=config.max_position_embeddings` (`pruning_model.py:958-960`; `convert_mlp.py:40,82`; `attention_primitives_hook.py:44`).
- **Tied embeddings:** yes. `_tied_weights_keys=["lm_head.weight"]` and `lm_head = nn.Linear(n_embd, vocab_size, bias=False)` (`modeling_gpt2.py:979,984`). There is **no unembedding bias**, and input and output vocab are the same.
- **Output head:**
  - LM tasks: softmax over the full vocab, next-token.
  - BCE tasks: per-vocab sigmoid (`train_new_models.py:84-150`).
- **What the hooks depend on** (`pruning_model.py:239-260, 590-615, 897-915`):
  - Modules: `transformer.wte`, `transformer.wpe`, `transformer.drop`, `transformer.h[l].attn.{c_attn, c_proj, num_heads, head_dim, split_size, scale_attn_weights, bias (causal buffer), resid_dropout}`, `transformer.h[l].mlp` (called as `module.forward`), `transformer.ln_f`, and `lm_head` (called as `module.forward`, so a bias **would** be applied).
  - Stage 1 also adds `c_proj.bias` into the output OA vectors (`patching.py:115-123`).
  - Stage 2 zeroes the V bias (`pruning_model.py:740-741`).
  - Stage 3 ignores `c_attn.bias` completely (`:1007, 1019-1020`). Q bias is replaced by a learned `q_bias_term`, initialised to zero (`:858`).
  - Split-MLP mode creates new `GPT2MLP(n_inner or 4*d, config)` objects (`:216-217`), so `config.n_inner` and `activation_function` matter.
- `primitives_helpers.py:437` and `show_heatmap.py:215,323,468` use `lm_head.weight` directly and **ignore any lm_head bias**. That only affects the heatmaps.

## 2. Dataset and collator format

**Tokenizer** (`patching_data.py:16-62`, `customTokenizer(vocab: list[str])`):
- Ids `0..n-1` are the given tokens.
- Then four specials: `<bos>=n`, `<sep>=n+1`, `<eos>=n+2`, `<pad>=n+3`.
- `len(tok)` is n+4. `tok.vocab` is a str→id dict in id order; `vocab_inv` is the reverse.
- It has `convert_ids_to_tokens` and `bos/sep/eos/pad_token_id`.
- It is not an HF tokenizer and sequences are generated directly as ids. Downstream plotting iterates `tokenizer.vocab` as tick labels (`attention_primitives_hook.py`, `logits_primitives_hook.py`), so **`len(tokenizer)` must equal `model.config.vocab_size`**. `delineate:102` also builds a `BaselineModel(len(tokenizer))` whose logits are KL-compared against the model's.

**Dataset protocol:**
- An `IterableDataset` whose `__iter__` yields `(instance: list[int], pos_ids: list[int], label: list[int])` forever.
- All three lists have the same length.
- Optional attribute `BCE=True` switches to the BCE collator and metrics.

**Typical generator** (e.g. `SortDataset`, `:218-249`):
- `instance = [bos] + x + [sep] + y + [eos]`.
- `label = copy(instance)`, then `label[:len(x)+2] = pad` (ignored).
- `pos_ids = range(offset, offset+len)`, where `offset ~ U[0, (max_test_length-len)*2]`, or 0 if `max_test_length == -1`.

**Collator** (`customCollator`, `train_new_models.py:22-39`):
- Right-pads `input_ids` and `labels` with `pad_id`.
- **Sets `labels[labels==pad_id] = -100`**.
- Pads `pos_ids` by repeating the last value.
- Returns `{"input_ids","position_ids","labels"}` as LongTensors.
- There is **no attention_mask**, so it relies on causality.
- The BCE collator pads labels with all-zero vectors, shape `(B, T, V)`.

**Loss and metric are next-token, i.e. shifted:**
- Logits at position t are scored against `labels[t+1]`.
- `patching.py:219-223, 300-304`:
  - KL: `F.kl_div(log_softmax(logits[:, :-1][labels[:,1:] != -100]), log_softmax(target …), log_target=True)`, default `reduction='mean'`.
  - Task CE uses `labels[:,1:]` with `ignore_index -100`.
- **Match accuracy** (`patching.py:385-396`):
  - Per sequence: `all_t( argmax pruned_logits[:, t] == argmax orig_logits[:, t]  OR  labels[:, t+1] == -100 )`.
  - Averaged over `num_test_step=200 × batch_size_for_pruning` sequences.
  - `acc_task` is the same check against the true labels.
- BCE variant: positions where the input is pad or eos are masked, and the check is all-vocab sign agreement.

**Task registration:**
- Two if/elif chains in `patching_data.py`:
  - `get_tokenizer_for_task(task, max_test_length)` (`:538`)
  - `get_dataset_for_task(task, tokenizer, length_range, max_test_length, other_config)` (`:578`)
- Both fall through to `FormalLangDataset`, which raises `NotImplementedError` for unknown names. Its regex `[Dd]_?(\d+)` at `:1545` can catch names that happen to contain `d<digits>`.
- The pipeline calls `get_tokenizer_and_dataset_for_task` (`:617`), imported by name in `patching.py:15`, `pruning_model.py:12` and `delineate:…`.
- No file edits are needed: monkeypatch `patching.get_tokenizer_and_dataset_for_task` (and `pruning_model.…`, `convert_mlp.…` as needed) from a driver before calling `patching.run.callback(config_path)`.

**Minimal template** (fixed input vocab, BOS, per-position label from a separate output vocab):

```python
class IBTask(IterableDataset):
    BCE = False
    def __init__(self, tok, in_tokens, out_tokens, length_range, gen_fn):
        # length_range = (min_n, max_n), counted WITHOUT BOS. InterpBench meta
        # min/max_seq_len INCLUDE BOS (tracr_benchmark_case.py:152-153, 326-331).
        self.tok, self.lo, self.hi, self.gen = tok, *length_range, gen_fn
        self.in_ids  = [tok.vocab[f"i{v}"] for v in in_tokens]
        self.out_ids = [tok.vocab[f"o{k}"] for k in range(len(out_tokens))]
    def __iter__(self):
        t = self.tok
        while True:
            n = random.randint(self.lo, self.hi)
            xs = random.choices(range(len(self.in_ids)), k=n)  # or InterpBench's own sampler
            ys = self.gen(xs)                                  # n output-class indices (from the HL/tracr program or LL argmax)
            inst  = [t.bos_token_id] + [self.in_ids[x] for x in xs] + [t.eos_token_id]  # trailing dummy, never scored
            label = [t.pad_token_id, t.pad_token_id] + [self.out_ids[y] for y in ys]    # label[i+1] = target of position i
            pos   = list(range(n + 1)) + [n]                   # offset 0 always; dummy reuses the last position
            yield inst, pos, label

def make_tok(in_tokens, n_out):
    return customTokenizer([f"i{v}" for v in in_tokens] + [f"o{k}" for k in range(n_out)])
```

How this lines up with the shifted metric:
- `labels[:,1:]` = `[pad(BOS position), y_1..y_n]`, aligned with logits at positions 0..n.
- The BOS position is ignored. InterpBench also treats BOS output as "redundant" (`tracr_dataset.py:61`, `hooked_tracr_transformer.py:151-154`).
- Output ids must never equal `pad_token_id`, which the disjoint layout above guarantees.
- Right-padding by the collator is exact for causal models. InterpBench always right-pads to `max_seq_len` with PAD (`tracr_benchmark_case.py:247-254`), and causal attention makes the prefix logits independent of later tokens.

## 3. Tokenizer and vocab

- Custom, whole-token, string-keyed (section 2). There is no HF tokenizer.
- Built-in tasks use digit strings `"0".."149"` (sort/copy/count), `ascii_lowercase` (majority), `["0","1"]`, or the formal-language sigma (`patching_data.py:538-576`, `:1552-1556`).
- **InterpBench mapping:** `d_vocab = |vocab| + 2` (BOS, PAD). For example case 52 has vocab `0..10` and `d_vocab 13`.
  - The TL input ids come from tracr's `tracr_input_encoder.encode` (`hooked_tracr_transformer.py:142-145`).
  - **Gap:** I did not confirm which TL row is BOS or PAD, or the order of the values. That needs `case.get_hl_model().tracr_input_encoder.encoding_map` (requires tracr/jax), or an empirical check.
  - The output class index k is the column of `W_U`; its decoding to values goes through `tracr_output_encoder`.
- Map TL BOS → `tok.bos_token_id` and TL PAD → `tok.pad_token_id`. The attention and logits primitive code special-cases `[sep, bos, eos, pad]` ids (`attention_primitives_hook.py:160-167`, `logits_primitives_hook.py:127-132`).

## 4. Constraints

- **Vocab size:** `model.vocab_size == len(tokenizer)`. One shared id space covers inputs and outputs, and `lm_head` emits all of it.
  - Use the disjoint layout `[inputs][outputs][4 specials]`, which comes to 70 or fewer ids for the small cases.
  - Give the logits of non-output ids a bias of −1e4 so argmax and KL ignore them. Do not use −inf: `kl_div` with `log_target` would produce NaN.
  - `d_vocab_out != d_vocab` is then fine.
  - Built-in task asserts (`len(tok)-4 >= max_test_length`, etc.) only apply to the built-in datasets.
- **Length and positions:** `pos_ids < n_positions`, because the one-hot pos variables have dimension `max_position_embeddings`. Use `n_positions = n_ctx + 1` with an extra row, or reuse the last position id for the dummy as in the template.
- **Random position offsets:** the decompiler's models were trained with random offsets, so they generalise across offsets. InterpBench models were trained only at offset 0, so **use offset 0 always**.
- `max_test_length` in the YAML is passed straight to the task factory and can be ignored by the custom dataset. Set `length_range` to the InterpBench range: n from `min_seq_len-1` to `max_seq_len-1`, i.e. 3–9 for case 52.
- `convert_to_code.py:193` slices `wpe.weight[:len(tokenizer.vocab)]`. This is harmless when `n_positions < vocab`, but worth noting.
- **Attention direction:** causal only.
  - 65 of 86 cases are causal and 21 are bidirectional.
  - Three of the causal cases are regression (`d_vocab_out=1`, cases 3, 4, 39) and two are `ioi` (LNPre). That leaves 62 usable.
- **Heads:** GPT2 requires `n_embd % n_head == 0` and uses `head_dim = n_embd // n_head` (`modeling_gpt2.py:173-179`). Nine cases have `4·d_head != d_model` (7, 18, 20, 21, 25, 26, 29, 35, 36), and the zero-mean trick below always adds dimensions. So heads must be zero-padded to `dh' = max(d_head, ceil((d_model+1)/n_heads))`, giving `n_embd = n_heads · dh'`.
- **Attention scaling:** GPT2 scales by `sqrt(head_dim)`. The SDPA path ignores `scale_attn_weights=False`, since no `scaling` kwarg is passed (`modeling_gpt2.py:330-343`). The robust fix is to keep `scale_attn_weights=True` and multiply `W_Q, b_Q` by `sqrt(dh'/d_head)`. Stage 3 honours the same flag (`pruning_model.py:1042`).
- **Activation:** TL `"gelu"` is exact erf GELU, which maps to GPT2 `activation_function="gelu"`, not the default `gelu_new`.
- Set every `*_pdrop` to 0.

## 5. Weight conversion: TL HookedTransformer (no LN) → GPT2LMHeadModel (exact)

**TL shapes** (verified on case 2):
- `embed.W_E (d_vocab, d)`, `pos_embed.W_pos (n_ctx, d)`
- `blocks.l.attn.W_Q/W_K/W_V (H, d, dh)`, `b_Q/b_K/b_V (H, dh)`, `W_O (H, dh, d)`, `b_O (d)`
- `blocks.l.mlp.W_in (d, d_mlp)`, `b_in`, `W_out (d_mlp, d)`, `b_out`
- `unembed.W_U (d, d_vocab_out)`, `b_U`
- Skip the buffers `attn.mask` and `attn.IGNORE`.

**GPT2 Conv1D convention:** `y = x @ W + b`, with W shaped (in, out).
- `c_attn.weight (D, 3D)`: column blocks `[Q | K | V]`; head h occupies columns `h·dh' : (h+1)·dh'` within each block.
- `c_proj.weight (D, D)`: rows indexed `h·dh' + j`.
- `mlp.c_fc (D, d_mlp)` and `mlp.c_proj (d_mlp, D)`.
- `wte (V, D)`, `wpe (n_pos, D)`, `lm_head.weight (V, D)`.

**Removing LN exactly.** The plan is to make LN-centering a no-op by keeping the residual stream zero-mean, and to make the scale exactly 1.

- **Writer map:** `A ∈ R^{d×D}` with `A[:, :d] = I` and `A[:, d] = −1`, other columns 0. Then `x' = x @ A = [x, −Σx, 0…]`, which has mean 0.
- **Reader map:** `R ∈ R^{D×d}` with `R[:d] = I`, other rows 0. Then `x' @ R = x`.
- **Identity LN module:** replace `ln_1`, `ln_2` and `ln_f` with
  ```python
  class IdLN(nn.Module):
      def __init__(s, D):
          super().__init__()
          s.weight = nn.Parameter(torch.ones(D), False)
          s.bias = nn.Parameter(torch.zeros(D), False)
          s.eps = 0.0
      def forward(s, x):
          return x
  ```
  This makes the original model's forward exact, and `linear_layer_norm` becomes `(x − 0)/sqrt(e^0 + 0)·1 = x`.
- **Config settings this relies on:** `linear_LN: False` and `lr_LN_var_for_pruning: 0`, so `LN_var` stays 0. `show_heatmap`'s `W_ln` is then the identity on zero-mean vectors.
- **OA vectors:** the learned OA vectors get centered but lose no expressivity for the readers.

**Weight mapping:**
```
wte[id(tok)]       = W_E[tl_id(tok)] @ A        ; unused rows (output ids, sep, eos) = 0
wpe[:n_ctx]        = W_pos @ A ;  wpe[n_ctx] = wpe[n_ctx-1]
for h:  s = sqrt(dh'/dh)
  c_attn.W[:, Qh][:, :dh] = R @ W_Q[h] * s      c_attn.b[Qh][:dh] = b_Q[h] * s
  c_attn.W[:, Kh][:, :dh] = R @ W_K[h]          c_attn.b[Kh] = 0     (b_K is softmax-invariant: exact)
  c_attn.W[:, Vh][:, :dh] = R @ W_V[h]          c_attn.b[Vh] = 0
  c_proj.W[h*dh' : h*dh'+dh] = W_O[h] @ A       (padded rows = 0)
c_proj.b    = (b_O + Σ_h b_V[h] @ W_O[h]) @ A   (fold b_V: attention weights sum to 1, exact;
                                                 needed because stage 2 zeroes the V bias and stage 3 drops it)
mlp.c_fc.W  = R @ W_in ;  c_fc.b = b_in ;  mlp.c_proj.W = W_out @ A ;  c_proj.b = b_out @ A
lm_head     = nn.Linear(D, V, bias=True):  weight[out_id(k)] = (R @ W_U)[:, k]ᵀ ;  bias[out_id(k)] = b_U[k]
              weight[other ids] = 0, bias[other ids] = -1e4
GPT2Config(vocab_size=V, n_positions=n_ctx+1, n_embd=D, n_layer=L, n_head=H, n_inner=d_mlp,
           activation_function="gelu", resid/embd/attn_pdrop=0, tie_word_embeddings=False,
           bos/eos/pad_token_id from tokenizer)
```

**Notes on the mapping:**
- **`b_Q`:** exact in stages 1 and 2. In stage 3 it is replaced by the learned `q_bias_term`, initialised to zero. An optional exact alternative is to route `b_Q` through a zero-mean constant direction written by `wpe`; at that point b_Q becomes part of the "wpe" path.
- **`b_U`:** the biased `lm_head` is used by all hooks, which call `module.forward`, but heatmap code ignores the bias. The alternative fold is the same zero-mean constant direction in `wpe`.

**Loading without editing files:**
- In the driver, set `patching.GPT2LMHeadModel` (and the same symbol in `delineate_curve_for_model`, `convert_mlp`, `convert_to_code`) to a shim class.
- The shim's `from_pretrained(path)` builds the converted model above. It must be called twice, since `patching.py:42,45` loads `model` and `orig_model` as separate objects.

**Check before pruning:**
- Assert `max|GPT2(ids, pos) − TL(ids)[..., out_ids] − …| < 1e-5` at scored positions.
- Assert that argmax over the restricted ids matches the TL argmax on InterpBench's own dataset.

**Open questions:**
1. The tracr BOS/PAD/value → TL id order.
2. Whether InterpBench "categorical" targets for every case are argmax of HL outputs. `tracr_dataset.py:56-64` suggests yes.
3. Split-MLP mode (`split_mlps: True`, the default) trains new randomly initialised `GPT2MLP`s per path, so stage-2 fidelity is not exact by construction. The README advises `split_mlps=False` if stage-2 match accuracy drops.