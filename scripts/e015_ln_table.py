"""E015: can a LayerNorm's input-dependent scale be written as a small lookup table over 1-2 program variables?
Model bce_aaaastar; data = all language strings len 1..50 x all offsets (as E008). For each LayerNorm: true scale
s = 1/sqrt(var+eps) per (input, position); candidate tables (key -> mean s); R^2 and size; exhaustive agreement when the
LayerNorm uses the table instead of its true scale. usage: python scripts/e015_ln_table.py"""
import json, os, sys
from collections import defaultdict
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import ibdecomp.adapter as ad  # noqa: E402
os.chdir(ad.PATCHING); torch.set_grad_enabled(False); torch.set_num_threads(4)
from transformers import GPT2LMHeadModel  # noqa: E402
from patching_data import get_tokenizer_and_dataset_for_task  # noqa: E402

name = "bce_aaaastar-@2l1h64d4lr01drop"; task = name.split("-")[0]
tok, ds = get_tokenizer_and_dataset_for_task(task, (0, 150), 150, {})
src = open(ROOT / "scripts" / "enumerate_check.py").read(); g = {}
exec(src[src.index("def language_strings"):src.index("strings = language_strings")], {"task": task, "lang": ds.language, **globals()}, g)
strings = g["language_strings"](50)
batches = []
for s in strings:
    n = len(s); offs = list(range(0, 150 - n + 1))
    ids = torch.tensor([[tok.bos_token_id] + [tok.vocab[c] for c in s] + [tok.eos_token_id]] * len(offs))
    pos = torch.tensor([list(range(o, o + n + 2)) for o in offs])
    j = torch.arange(n + 2).expand(len(offs), -1)                       # position within the string (0 = BOS)
    o = torch.tensor(offs).view(-1, 1).expand(-1, n + 2)
    batches.append(dict(ids=ids, pos=pos, j=j, o=o, n=torch.full_like(j, n)))
model = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / name).eval()
lns = {f"L{l}.ln_1": model.transformer.h[l].ln_1 for l in range(len(model.transformer.h))}
lns.update({f"L{l}.ln_2": model.transformer.h[l].ln_2 for l in range(len(model.transformer.h))}); lns["ln_f"] = model.transformer.ln_f

KEYS = {
    "constant": lambda b: torch.zeros_like(b["j"]),
    "start_flag": lambda b: (b["j"] == 0).long(),
    "j (count so far)": lambda b: b["j"],
    "j mod 4": lambda b: b["j"] % 4 + 4 * (b["j"] == 0).long(),   # BOS kept separate
    "abs position": lambda b: b["pos"],
    "offset": lambda b: b["o"],
    "(j mod 4, start)": lambda b: b["j"] % 4 + 4 * (b["j"] == 0).long(),
    "(j, offset)": lambda b: b["j"] * 1000 + b["o"],
    "length n [non-causal, diagnostic]": lambda b: b["n"] * 100 + b["j"],
}

# record true scales (non-EOS positions)
cur = {}
hs = [m.register_forward_hook(lambda mod, inp, out, k=k: cur.__setitem__(k, 1 / (inp[0].var(-1, unbiased=False) + mod.eps).sqrt())) for k, m in lns.items()]
base, S = [], {k: [] for k in lns}
for b in batches:
    base.append(model(input_ids=b["ids"], position_ids=b["pos"]).logits)
    for k in lns:
        S[k].append(cur[k])
for h in hs: h.remove()

def fit(k, key):
    sums, cnts = defaultdict(float), defaultdict(int)
    for b, s in zip(batches, S[k]):
        kk = KEYS[key](b)[:, :-1].flatten().tolist(); vv = s[:, :-1].flatten().tolist()
        for a, v in zip(kk, vv):
            sums[a] += v; cnts[a] += 1
    table = {a: sums[a] / cnts[a] for a in sums}
    allv = torch.cat([s[:, :-1].flatten() for s in S[k]])
    pred = torch.cat([torch.tensor([table[a] for a in KEYS[key](b)[:, :-1].flatten().tolist()]) for b in batches])
    r2 = 1 - ((allv - pred) ** 2).sum().item() / ((allv - allv.mean()) ** 2).sum().item()
    return table, r2

def agreement(replace):
    """replace: {ln: (key, table)}; those LayerNorms use the table scale, the others their true scale."""
    saved, curS = {}, {}
    for k, (key, table) in replace.items():
        m = lns[k]; saved[k] = m.forward
        m.forward = (lambda x, m=m, k=k: (x - x.mean(-1, keepdim=True)) * curS[k] * m.weight + m.bias)
    ok = tot = 0
    for b, lb in zip(batches, base):
        for k, (key, table) in replace.items():
            curS[k] = torch.tensor([[table.get(a, 0.0) for a in row] for row in KEYS[key](b).tolist()]).unsqueeze(-1)
        lo = model(input_ids=b["ids"], position_ids=b["pos"]).logits
        mask = (b["ids"] == tok.pad_token_id) | (b["ids"] == tok.eos_token_id)
        ag = (((lo > 0) == (lb > 0)).all(-1) | mask).all(-1); ok += ag.sum().item(); tot += len(ag)
    for k in replace: lns[k].forward = saved[k]
    return ok / tot

res = dict(model=name, inputs=sum(len(b["ids"]) for b in batches), per_ln={})
for k in lns:
    row = {}
    for key in KEYS:
        table, r2 = fit(k, key)
        row[key] = dict(r2=round(r2, 4), cells=len(table))
        if k in ("L1.ln_1", "L0.ln_2") or key in ("constant", "j mod 4", "j (count so far)"):
            row[key]["agreement_alone"] = round(agreement({k: (key, table)}), 4)
    res["per_ln"][k] = row
    print(k, json.dumps(row), flush=True)

# all four failing LayerNorms (E008/E009) replaced by small readable tables together, L1.ln_2 linear (constant)
for key in ("j mod 4", "j (count so far)", "(j mod 4, start)"):
    rep = {k: (key, fit(k, key)[0]) for k in ("L0.ln_1", "L0.ln_2", "L1.ln_1", "ln_f")}
    rep["L1.ln_2"] = ("constant", fit("L1.ln_2", "constant")[0])
    res[f"all_failing_LNs_as_{key}"] = round(agreement(rep), 4)
    print(key, res[f"all_failing_LNs_as_{key}"], flush=True)
rep = {k: ("constant", fit(k, "constant")[0]) for k in lns}
res["all_LNs_constant (decompiler's linear LN)"] = round(agreement(rep), 4)
# readable table for the culprit
t, _ = fit("L1.ln_1", "j mod 4")
res["L1.ln_1_table_j_mod_4"] = {("BOS" if a >= 4 else f"j%4={a}"): round(v, 4) for a, v in sorted(t.items())}
out = ROOT / "runs" / "E015"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / "ln_table_aaaastar.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_ln"}, indent=1))
