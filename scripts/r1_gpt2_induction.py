"""R1: identify GPT-2 small's induction circuit on a finite domain, and test redundancy (notes/realmodel/).

Domain: <|endoftext|> + s + s, where s is a sequence of n DISTINCT tokens drawn from a fixed set of K single-token words
(all permutations: K!/(K-n)! inputs). Task readout: at each second-half position i (predicting the token that followed
the earlier occurrence), the answer is the argmax over the K words (restricted readout). We measure:
  * accuracy of the restricted readout vs the correct next token,
  * per-head previous-token score and induction score (attention patterns),
  * per-head necessity: accuracy and agreement with the model after zero- and mean-ablating each head's output,
  * redundancy: pairs/sets of top induction heads ablated jointly,
  * single-swap relevance with effect sizes (head output swapped with its value on a donor input).
usage: python scripts/r1_gpt2_induction.py [--K 10] [--n 4]
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--K", type=int, default=10)
ap.add_argument("--n", type=int, default=4)
a = ap.parse_args()
torch.set_grad_enabled(False)
torch.set_num_threads(3)
from transformer_lens import HookedTransformer  # noqa: E402

model = HookedTransformer.from_pretrained("gpt2", device="cpu")
model.eval()
WORDS = [" cat", " dog", " house", " tree", " car", " book", " water", " river", " stone", " bird",
         " table", " chair", " apple", " green", " music", " light"][: a.K]
ids = [model.to_single_token(w) for w in WORDS]
bos = model.tokenizer.bos_token_id
seqs = list(itertools.permutations(range(a.K), a.n))
toks = torch.tensor([[bos] + [ids[i] for i in s] * 2 for s in seqs])
N, T = toks.shape
n = a.n
second = list(range(n + 1, 2 * n))  # positions in 2nd half whose next token is determined by induction
target = torch.tensor([[ids[s[(p - n - 1) + 1]] for p in second] for s in seqs])  # token after the earlier occurrence
idx_target = torch.tensor([[s[(p - n - 1) + 1] for p in second] for s in seqs])
word_ids = torch.tensor(ids)
L, H = model.cfg.n_layers, model.cfg.n_heads
print(f"domain: K={a.K} words, n={n}, {N} sequences of length {T}", flush=True)


def readout(logits):
    return logits[:, second][:, :, word_ids].argmax(-1)  # index into WORDS


def run(hooks=None, bs=1024):
    outs = []
    for i in range(0, N, bs):
        lg = model.run_with_hooks(toks[i:i + bs], fwd_hooks=hooks or [])
        outs.append(readout(lg))
    return torch.cat(outs)


t0 = time.perf_counter()
base = run()
acc = (base == idx_target).float().mean().item()
seq_acc = (base == idx_target).all(-1).float().mean().item()
print(f"restricted-readout accuracy: positions {acc:.4f}, sequences {seq_acc:.4f}  ({time.perf_counter() - t0:.1f}s)", flush=True)

# attention scores (sample of 512 sequences)
sub = toks[:512]
_, cache = model.run_with_cache(sub, names_filter=lambda nm: nm.endswith("hook_pattern"))
prev, ind = torch.zeros(L, H), torch.zeros(L, H)
for l in range(L):
    pat = cache[f"blocks.{l}.attn.hook_pattern"]  # [b, H, q, k]
    prev[l] = torch.stack([pat[:, :, q, q - 1] for q in range(2, T)], -1).mean((0, -1))
    ind[l] = torch.stack([pat[:, :, q, q - n + 1] for q in range(n + 1, T)], -1).mean((0, -1))
top_ind = sorted(((ind[l, h].item(), l, h) for l in range(L) for h in range(H)), reverse=True)[:8]
top_prev = sorted(((prev[l, h].item(), l, h) for l in range(L) for h in range(H)), reverse=True)[:5]
print("top induction heads:", [(f"L{l}H{h}", round(v, 3)) for v, l, h in top_ind])
print("top previous-token heads:", [(f"L{l}H{h}", round(v, 3)) for v, l, h in top_prev], flush=True)

# mean head outputs for mean ablation
_, cache = model.run_with_cache(toks[:2048], names_filter=lambda nm: nm.endswith("hook_z"))
mean_z = {l: cache[f"blocks.{l}.attn.hook_z"].mean(0, keepdim=True) for l in range(L)}
del cache


def ablate_hooks(heads, mode):
    by_layer = {}
    for (l, h) in heads:
        by_layer.setdefault(l, []).append(h)
    hooks = []
    for l, hs in by_layer.items():
        def fn(z, hook, hs=hs, l=l):
            for h in hs:
                z[:, :, h] = 0.0 if mode == "zero" else mean_z[l][:, : z.shape[1], h]
            return z
        hooks.append((f"blocks.{l}.attn.hook_z", fn))
    return hooks


def stats(pred):
    return dict(acc=round((pred == idx_target).float().mean().item(), 4),
                agree_seq=round((pred == base).all(-1).float().mean().item(), 4))


t0 = time.perf_counter()
single = {}
for l in range(L):
    for h in range(H):
        single[f"L{l}H{h}"] = {m: stats(run(ablate_hooks([(l, h)], m))) for m in ("mean", "zero")}
print(f"single-head ablations done ({time.perf_counter() - t0:.0f}s)", flush=True)
worst = sorted(single.items(), key=lambda kv: kv[1]["mean"]["agree_seq"])[:12]
print("most necessary heads (mean ablation, seq agreement):", [(k, v["mean"]["agree_seq"]) for k, v in worst], flush=True)

# redundancy among top induction heads
cand = [(l, h) for _, l, h in top_ind[:6]]
joint = {}
for r in range(2, len(cand) + 1):
    for combo in itertools.combinations(cand, r):
        if r > 3 and combo != tuple(cand[:r]):
            continue
        key = "+".join(f"L{l}H{h}" for l, h in combo)
        joint[key] = {m: stats(run(ablate_hooks(list(combo), m))) for m in ("mean",)}
print("joint ablations of top induction heads (mean):", {k: v["mean"]["agree_seq"] for k, v in joint.items()}, flush=True)

# single-swap relevance with effect sizes for top heads (donor = random permutation)
g = torch.Generator().manual_seed(0)
perm = torch.randperm(N, generator=g)
_, cache = model.run_with_cache(toks, names_filter=lambda nm: nm.endswith("hook_z"))
zall = {l: cache[f"blocks.{l}.attn.hook_z"] for l in range(L)}
del cache
swap = {}
for _, l, h in top_ind[:6] + top_prev[:3]:
    def fn(z, hook, l=l, h=h, start=[0]):
        return z
    preds = []
    for i in range(0, N, 1024):
        sl = slice(i, min(i + 1024, N))
        def hk(z, hook, l=l, h=h, sl=sl):
            z[:, :, h] = zall[l][perm[sl]][:, :, h]
            return z
        preds.append(readout(model.run_with_hooks(toks[sl], fwd_hooks=[(f"blocks.{l}.attn.hook_z", hk)])))
    pr = torch.cat(preds)
    swap[f"L{l}H{h}"] = round((pr != base).any(-1).float().mean().item(), 4)
print("single-swap effect size (share of sequences whose answer changes):", swap, flush=True)

out = dict(domain=dict(K=a.K, n=n, words=WORDS, N=N, T=T), base_acc=acc, base_seq_acc=seq_acc,
           top_induction=[(f"L{l}H{h}", v) for v, l, h in top_ind], top_prev=[(f"L{l}H{h}", v) for v, l, h in top_prev],
           single_ablation=single, joint_ablation=joint, single_swap_effect=swap)
(ROOT / "notes" / "realmodel" / "results").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "notes" / "realmodel" / "results" / f"R1_K{a.K}_n{n}.json", "w"), indent=1)
print("saved")
