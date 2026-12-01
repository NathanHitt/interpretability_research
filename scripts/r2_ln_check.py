"""R2 step 3 (D16): linearise each of GPT-2's 25 LayerNorms alone (variance -> its mean over the domain) and measure
agreement with the unmodified reduced model on the induction domain (all n=3, n=4 sequences + 3,000 n=5). Agreement =
same argmax at every labelled position of a sequence; also token-level agreement. Then all LNs linear together, and the
proposed ln_modes (linear where >= 0.99)."""
import itertools, json, random, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ibdecomp.adapter as ad  # noqa: E402
from transformers import GPT2LMHeadModel  # noqa: E402
torch.set_grad_enabled(False); torch.set_num_threads(4)
m = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / "gpt2ind-@12l12h64d").eval()
rng = random.Random(0)
batches = []
for n in (3, 4, 5):
    seqs = list(itertools.permutations(range(10), n))
    if len(seqs) > 3000:
        seqs = rng.sample(seqs, 3000)
    ids = torch.tensor([[10] + list(s) * 2 for s in seqs])
    batches.append((ids, n))
lns = {}
for l, blk in enumerate(m.transformer.h):
    lns[f"L{l}.ln_1"] = blk.ln_1; lns[f"L{l}.ln_2"] = blk.ln_2
lns["ln_f"] = m.transformer.ln_f


def preds(ids, n):
    out = []
    for i in range(0, len(ids), 1000):
        lg = m(input_ids=ids[i:i + 1000]).logits
        out.append(lg[:, n + 1:2 * n].argmax(-1))
    return torch.cat(out)


base = [preds(ids, n) for ids, n in batches]
cur = {}
hs = [mod.register_forward_hook(lambda md, inp, o, k=k: cur.setdefault(k, []).append(inp[0].var(-1, unbiased=False).flatten()))
      for k, mod in lns.items()]
for ids, n in batches:
    for i in range(0, len(ids), 1000):
        m(input_ids=ids[i:i + 1000])
for h in hs: h.remove()
meanvar = {k: torch.cat(v).mean().item() for k, v in cur.items()}
spread = {k: round((torch.cat(v).max() / torch.cat(v).min()).item(), 1) for k, v in cur.items()}


def agreement(lin):
    saved = {}
    for k in lin:
        mod = lns[k]; c = meanvar[k]; saved[k] = mod.forward
        mod.forward = (lambda x, mod=mod, c=c: (x - x.mean(-1, keepdim=True)) / (c + mod.eps) ** 0.5 * mod.weight + mod.bias)
    seq_ok = tot = tok_ok = tok_tot = 0
    for (ids, n), b in zip(batches, base):
        p = preds(ids, n)
        seq_ok += (p == b).all(-1).sum().item(); tot += len(b)
        tok_ok += (p == b).sum().item(); tok_tot += b.numel()
    for k in lin: lns[k].forward = saved[k]
    return round(seq_ok / tot, 4), round(tok_ok / tok_tot, 4)


res = dict(inputs=sum(len(b[0]) for b in batches), variance_spread_max_over_min=spread, one_at_a_time={})
for k in lns:
    res["one_at_a_time"][k] = agreement([k])
    print(k, res["one_at_a_time"][k], "spread", spread[k], flush=True)
res["all_linear"] = agreement(list(lns))
lin_ok = [k for k, v in res["one_at_a_time"].items() if v[0] >= 0.99]
res["proposed_ln_modes"] = {k: ("linear" if k in lin_ok else "frozen") for k in lns}
res["linear_where_passing_together"] = agreement(lin_ok)
print("all linear", res["all_linear"], "| linear where passing (", len(lin_ok), "LNs ) together", res["linear_where_passing_together"], flush=True)
out = ROOT / "notes" / "realmodel" / "results"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / "R2_ln_check.json", "w"), indent=1)
