"""Diagnose the linear-LayerNorm assumption on Huang et al.'s BCE models: how much does each LayerNorm's input variance
vary over EVERY input (all language strings len 1..50 x all offsets), and how much of that spread is explained by the
absolute position id, by the position within the string, or by (string length, position within string)?
usage: python scripts/ln_variance_diag.py <saved model name> [--max_len 50]"""
import sys, os, math
from collections import defaultdict
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import ibdecomp.adapter as ad
os.chdir(ad.PATCHING); torch.set_grad_enabled(False)
from transformers import GPT2LMHeadModel
from patching_data import get_tokenizer_and_dataset_for_task
name = sys.argv[1]; max_len = int(sys.argv[sys.argv.index("--max_len") + 1]) if "--max_len" in sys.argv else 50
task = name.split("-")[0]
tok, ds = get_tokenizer_and_dataset_for_task(task, (0, 150), 150, {})
src = open(ROOT / "scripts" / "enumerate_check.py").read()
g = {}; exec(src[src.index("def language_strings"):src.index("strings = language_strings")], {"task": task, "lang": ds.language, **globals()}, g)
strings = g["language_strings"](max_len)
model = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / name).eval()
lns = {f"L{l}.ln_1": model.transformer.h[l].ln_1 for l in range(len(model.transformer.h))}
lns.update({f"L{l}.ln_2": model.transformer.h[l].ln_2 for l in range(len(model.transformer.h))}); lns["ln_f"] = model.transformer.ln_f
rec = defaultdict(list); cur = {}
hooks = [m.register_forward_hook(lambda mod, inp, out, k=k: cur.__setitem__(k, inp[0].var(-1, unbiased=False))) for k, m in lns.items()]
for s in strings:
    n = len(s); offs = list(range(0, 150 - n + 1))
    ids = torch.tensor([[tok.bos_token_id] + [tok.vocab[c] for c in s] + [tok.eos_token_id]] * len(offs))
    pos = torch.tensor([list(range(o, o + n + 2)) for o in offs])
    model(input_ids=ids, position_ids=pos)
    for k, v in cur.items():  # v: [n_offs, n+2]; skip the EOS position (masked in the BCE metric)
        for oi, o in enumerate(offs):
            for i in range(n + 1):
                rec[k].append((v[oi, i].item(), o + i, i, n))
for h in hooks: h.remove()
def explained(vals, keyfn):
    tot = torch.tensor([v[0] for v in vals]); groups = defaultdict(list)
    for v in vals: groups[keyfn(v)].append(v[0])
    within = sum(((torch.tensor(gv) - torch.tensor(gv).mean()) ** 2).sum().item() for gv in groups.values())
    return 1 - within / ((tot - tot.mean()) ** 2).sum().item()
print(f"{name}: {len(strings)} strings, LayerNorm input variance over all (string, offset, position) points")
for k, vals in rec.items():
    t = torch.tensor([v[0] for v in vals])
    print(f"  {k:8s} mean {t.mean():8.3f}  min {t.min():8.3f}  max {t.max():8.3f}  max/min {t.max()/t.min():7.2f}  CV {t.std()/t.mean():.3f}"
          f" | variance explained by: abs position {explained(vals, lambda v: v[1]):.3f}, pos-in-string {explained(vals, lambda v: v[2]):.3f},"
          f" (length, pos-in-string) {explained(vals, lambda v: (v[3], v[2])):.3f}")
