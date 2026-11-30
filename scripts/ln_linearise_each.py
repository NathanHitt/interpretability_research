"""Linearise ONE LayerNorm at a time (variance -> its mean over all inputs, as the linear-LN assumption does) and
measure exhaustive agreement with the original model (BCE sign rule, all language strings len 1..50 x all offsets).
usage: python scripts/ln_linearise_each.py <saved model name>"""
import sys, os
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import ibdecomp.adapter as ad
os.chdir(ad.PATCHING); torch.set_grad_enabled(False)
from transformers import GPT2LMHeadModel
from patching_data import get_tokenizer_and_dataset_for_task
name = sys.argv[1]; task = name.split("-")[0]
tok, ds = get_tokenizer_and_dataset_for_task(task, (0, 150), 150, {})
src = open(ROOT / "scripts" / "enumerate_check.py").read(); g = {}
exec(src[src.index("def language_strings"):src.index("strings = language_strings")], {"task": task, "lang": ds.language, **globals()}, g)
strings = g["language_strings"](50)
batches = []
for s in strings:
    n = len(s); offs = list(range(0, 150 - n + 1))
    ids = torch.tensor([[tok.bos_token_id] + [tok.vocab[c] for c in s] + [tok.eos_token_id]] * len(offs))
    pos = torch.tensor([list(range(o, o + n + 2)) for o in offs]); batches.append((ids, pos))
model = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / name).eval()
lns = {f"L{l}.ln_1": model.transformer.h[l].ln_1 for l in range(len(model.transformer.h))}
lns.update({f"L{l}.ln_2": model.transformer.h[l].ln_2 for l in range(len(model.transformer.h))}); lns["ln_f"] = model.transformer.ln_f
base = [model(input_ids=i, position_ids=p).logits for i, p in batches]
# mean input variance per LN (over non-EOS positions)
acc = {k: [] for k in lns}; cur = {}
hs = [m.register_forward_hook(lambda mod, inp, out, k=k: cur.__setitem__(k, inp[0][:, :-1].var(-1, unbiased=False).flatten())) for k, m in lns.items()]
for i, p in batches:
    model(input_ids=i, position_ids=p)
    for k in lns: acc[k].append(cur[k])
for h in hs: h.remove()
meanvar = {k: torch.cat(v).mean().item() for k, v in acc.items()}
def agreement(lin):
    saved = {}
    for k in lin:
        m = lns[k]; c = meanvar[k]; saved[k] = m.forward
        m.forward = (lambda x, m=m, c=c: (x - x.mean(-1, keepdim=True)) / (c + m.eps) ** 0.5 * m.weight + m.bias)
    ok = tot = 0
    for (i, p), lb in zip(batches, base):
        lo = model(input_ids=i, position_ids=p).logits
        mask = (i == tok.pad_token_id) | (i == tok.eos_token_id)
        ag = (((lo > 0) == (lb > 0)).all(-1) | mask).all(-1); ok += ag.sum().item(); tot += len(ag)
    for k in lin: lns[k].forward = saved[k]
    return ok / tot
print(f"{name}: {sum(len(b[0]) for b in batches)} inputs")
for k in lns: print(f"  linearise only {k:8s}: agreement {agreement([k]):.4f}")
print(f"  linearise ALL          : agreement {agreement(list(lns)):.4f}")
