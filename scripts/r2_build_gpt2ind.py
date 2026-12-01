"""R2 step 1: build an EXACT reduced copy of GPT-2 small for the induction domain, in the decompiler's format.
Vocabulary = 10 R1 words + 4 decompiler specials (bos/sep/eos/pad -> <|endoftext|> embedding); positions = first 16;
all layers and LayerNorms unchanged. Verified against the full GPT-2 on the domain (logits of kept tokens).
Saves saved_models/gpt2ind-@12l12h64d/ (GPT2LMHeadModel + gpt2_meta.json)."""
import itertools, json, random, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ibdecomp.adapter as ad  # noqa: E402
from transformers import GPT2LMHeadModel, GPT2TokenizerFast, GPT2Config  # noqa: E402
torch.set_grad_enabled(False)
WORDS = [" cat", " dog", " house", " tree", " car", " book", " water", " river", " stone", " bird"]
P = 16
full = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
tk = GPT2TokenizerFast.from_pretrained("gpt2")
wid = [tk.encode(w) for w in WORDS]
assert all(len(x) == 1 for x in wid), wid
wid = [x[0] for x in wid]
eot = tk.eos_token_id
keep = wid + [eot] * 4                        # ids 0-9 words, 10 bos, 11 sep, 12 eos, 13 pad (customTokenizer order)
cfg = GPT2Config(**{**full.config.to_dict(), "vocab_size": len(keep), "n_positions": P, "n_ctx": P})
cfg.gpt2ind = dict(words=WORDS)
red = GPT2LMHeadModel(cfg).eval()
sd = {k: v for k, v in full.state_dict().items()}
sd["transformer.wte.weight"] = sd["transformer.wte.weight"][keep].clone()
sd["transformer.wpe.weight"] = sd["transformer.wpe.weight"][:P].clone()
sd["lm_head.weight"] = sd["transformer.wte.weight"]
missing, unexpected = red.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".attn.bias") and not k.endswith("masked_bias")}, strict=False)
assert not [m for m in missing if not (m.endswith("attn.bias") or m.endswith("masked_bias"))], missing
red.tie_weights()

# exactness on the domain: mixed periods n = 3, 4, 5
rng = random.Random(0)
worst = 0.0
for n in (3, 4, 5):
    seqs = list(itertools.permutations(range(10), n)); seqs = rng.sample(seqs, min(500, len(seqs)))
    full_ids = torch.tensor([[eot] + [wid[i] for i in s] * 2 for s in seqs])
    red_ids = torch.tensor([[10] + list(s) * 2 for s in seqs])
    a = full(input_ids=full_ids).logits[:, :, torch.tensor(keep)]
    b = red(input_ids=red_ids).logits
    worst = max(worst, (a - b).abs().max().item())
print("max |logit difference| reduced vs full GPT-2 on the domain:", worst)
assert worst < 1e-3
out = ad.SAVED_MODELS / "gpt2ind-@12l12h64d"
out.mkdir(parents=True, exist_ok=True)
red.save_pretrained(out)
meta = dict(task="gpt2ind", words=WORDS, vocab_names=[w.strip() for w in WORDS], gpt2_ids=wid, specials_map_to=eot,
            n_positions=P, periods=[3, 4, 5], exactness_max_abs_logit_diff=worst)
json.dump(meta, open(out / "gpt2_meta.json", "w"), indent=1)
print("saved", out)
