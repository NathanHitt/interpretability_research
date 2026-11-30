"""Speedup experiments S1 + S2 (notes/speedups/): head-level single-swap relevance on InterpBench models.

For every attention head (l, h):
  NAIVE exact (reference): replace the head's output by its output on a donor input (D random donor permutations over
    the input set), recompute the WHOLE model, record the share of inputs whose answer vector changes; relevant iff > 0.
  FAST exact (S2): same swaps, but reuse the cached residual stream before layer l and recompute only layer l's
    attention sum onward; stop at the first flip (relevant). Must give identical verdicts.
  ATTRIBUTION (S1, EAP-style): metric M(x) = sum over positions of (top logit - runner-up logit) at the clean answer;
    gradient g = dM/d(head output) at the clean input, ONE backward per input (donor-independent);
    score = mean over (x, donor) of |(a_h(x') - a_h(x)) . g|.  Compared with exact relevance.
Inputs: all inputs when |vocab|^n <= 20,000, else 20,000 sampled. Models: plain-torch forward of TL weights.
usage: python scripts/s1s2_relevance.py <case or planted name> [...]   (planted: 24pa50 etc.)
"""
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ibdecomp.cases import HF_DIR, load_case  # noqa: E402

D = 5
OUT = ROOT / "notes" / "speedups" / "results"
torch.set_num_threads(2)


def setup(name):
    cid = "24" if name.startswith("24p") else name
    c = load_case(cid)
    sd, cfg = c.load_ll()
    if name != cid:
        sd = torch.load(HF_DIR / "planted" / name / "ll_model.pth", map_location="cpu", weights_only=True)
    n = c.n_tokens
    if len(c.vocab) ** n <= 20_000:
        xs = [list(x) for x in itertools.product(c.vocab, repeat=n)]
        exhaustive = True
    else:
        rng = random.Random(0)
        xs = [c.sample_input(rng) for _ in range(20_000)]
        exhaustive = False
    toks = torch.tensor([[c.token_map.index("BOS")] + [c.token_map.index(v) for v in x] for x in xs])
    return c, sd, cfg, toks, exhaustive


class Model:
    def __init__(self, sd, cfg):
        self.sd, self.cfg = sd, cfg
        self.L, self.H = cfg["n_layers"], cfg["n_heads"]
        self.act = {"gelu": F.gelu, "gelu_new": lambda z: F.gelu(z, approximate="tanh")}[cfg["act_fn"]]
        self.causal = cfg["attention_dir"] == "causal"

    def heads(self, l, x):
        """per-head outputs [B,T,H,d] of layer l given residual x."""
        sd, p = self.sd, f"blocks.{l}."
        T = x.shape[1]
        q = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_Q"]) + sd[p + "attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_K"]) + sd[p + "attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_V"]) + sd[p + "attn.b_V"]
        s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(self.cfg["d_head"])
        if self.causal:
            s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        z = torch.einsum("bhqk,bkhe->bqhe", s.softmax(-1), v)
        return torch.einsum("bqhe,hed->bqhd", z, sd[p + "attn.W_O"])

    def finish_layer(self, l, x, head_out):
        p = f"blocks.{l}."
        x = x + head_out.sum(2) + self.sd[p + "attn.b_O"]
        return x + self.act(x @ self.sd[p + "mlp.W_in"] + self.sd[p + "mlp.b_in"]) @ self.sd[p + "mlp.W_out"] + self.sd[p + "mlp.b_out"]

    def embed(self, toks):
        return self.sd["embed.W_E"][toks] + self.sd["pos_embed.W_pos"][: toks.shape[1]]

    def logits(self, x):
        return x @ self.sd["unembed.W_U"] + self.sd["unembed.b_U"]

    def run(self, toks, swap=None, start_l=0, x_start=None):
        """Full (or partial from start_l with residual x_start) forward; swap=(l, h, donor_perm, donor_head_out)."""
        x = self.embed(toks) if x_start is None else x_start
        for l in range(start_l, self.L):
            ho = self.heads(l, x)
            if swap is not None and swap[0] == l:
                ho = ho.clone()
                ho[:, :, swap[1]] = swap[3]
            x = self.finish_layer(l, x, ho)
        return self.logits(x)


def answers(lg):
    return lg[:, 1:].argmax(-1)


def main(name):
    c, sd, cfg, toks, exhaustive = setup(name)
    M = Model(sd, cfg)
    N = toks.shape[0]
    g = torch.Generator().manual_seed(0)
    perms = [torch.randperm(N, generator=g) for _ in range(D)]
    torch.set_grad_enabled(False)
    # clean pass with caches
    resid_pre, head_out = [], []
    x = M.embed(toks)
    for l in range(M.L):
        resid_pre.append(x)
        ho = M.heads(l, x)
        head_out.append(ho)
        x = M.finish_layer(l, x, ho)
    base = answers(M.logits(x))
    heads = [(l, h) for l in range(M.L) for h in range(M.H)]

    # ---- NAIVE exact: full recompute per (head, donor perm)
    t0 = time.perf_counter()
    naive = {}
    for (l, h) in heads:
        changed = torch.zeros(N, dtype=torch.bool)
        for perm in perms:
            lg = M.run(toks, swap=(l, h, perm, head_out[l][perm][:, :, h]))
            changed |= (answers(lg) != base).any(-1)
        naive[(l, h)] = changed.float().mean().item()
    t_naive = time.perf_counter() - t0

    # ---- FAST exact: downstream-only recompute from cached residual, chunked, early exit on first flip
    t0 = time.perf_counter()
    fast = {}
    chunk = 4096
    for (l, h) in heads:
        rel = False
        for perm in perms:
            for i in range(0, N, chunk):
                idx = torch.arange(i, min(i + chunk, N))
                ho = head_out[l][idx].clone()
                ho[:, :, h] = head_out[l][perm[idx]][:, :, h]
                xx = M.finish_layer(l, resid_pre[l][idx], ho)
                lg = M.run(toks[idx], start_l=l + 1, x_start=xx) if l + 1 < M.L else M.logits(xx)
                if (answers(lg) != base[idx]).any():
                    rel = True
                    break
            if rel:
                break
        fast[(l, h)] = rel
    t_fast = time.perf_counter() - t0

    # ---- ATTRIBUTION (EAP-style), one backward per input batch, donor-independent gradient
    t0 = time.perf_counter()
    torch.set_grad_enabled(True)
    score = {hd: 0.0 for hd in heads}
    for i in range(0, N, chunk):
        idx = torch.arange(i, min(i + chunk, N))
        x = M.embed(toks[idx])
        outs = []
        for l in range(M.L):
            ho = M.heads(l, x).detach().requires_grad_(True)
            outs.append(ho)
            x = M.finish_layer(l, x, ho)
        lg = M.logits(x)[:, 1:]
        top2 = lg.topk(2, -1).values
        metric = (top2[..., 0] - top2[..., 1]).sum()
        grads = torch.autograd.grad(metric, outs)
        with torch.no_grad():
            for (l, h) in heads:
                gr = grads[l][:, :, h]
                for perm in perms:
                    diff = head_out[l][perm[idx]][:, :, h] - head_out[l][idx][:, :, h]
                    score[(l, h)] += (diff * gr).sum((-1, -2)).abs().sum().item() / (N * D)
    torch.set_grad_enabled(False)
    t_attr = time.perf_counter() - t0

    rel_set = {hd for hd in heads if naive[hd] > 0}
    agree = all(fast[hd] == (hd in rel_set) for hd in heads)
    # S1 statistics
    import numpy as np
    from scipy.stats import pearsonr, spearmanr
    xs_ = np.array([score[hd] for hd in heads]); ys_ = np.array([naive[hd] for hd in heads])
    sp = spearmanr(xs_, ys_).correlation if len(set(ys_)) > 1 else float("nan")
    pr = pearsonr(xs_, ys_)[0] if len(set(ys_)) > 1 else float("nan")
    rel_scores = [score[hd] for hd in rel_set]; irr_scores = [score[hd] for hd in heads if hd not in rel_set]
    separated = (min(rel_scores) > max(irr_scores)) if rel_scores and irr_scores else None
    # how many irrelevant heads would be missed if we certified "irrelevant" by score below the smallest relevant score
    false_neg = sorted([f"L{l}H{h}" for (l, h) in rel_set if irr_scores and score[(l, h)] <= max(irr_scores)])
    res = dict(model=name, task=c.description, inputs=N, exhaustive=exhaustive, donors=D, heads=len(heads),
               n_relevant=len(rel_set), t_naive_s=round(t_naive, 2), t_fast_s=round(t_fast, 2),
               speedup_fast=round(t_naive / t_fast, 2), fast_verdicts_identical=agree, t_attr_s=round(t_attr, 2),
               spearman=round(float(sp), 3), pearson=round(float(pr), 3), r2=round(float(pr) ** 2, 3),
               perfect_separation=separated, relevant_heads_scoring_at_or_below_an_irrelevant_head=false_neg,
               per_head={f"L{l}H{h}": dict(exact_change_frac=round(naive[(l, h)], 4), attribution=round(score[(l, h)], 4),
                                           fast_relevant=fast[(l, h)]) for (l, h) in heads})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"S1S2_{name}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_head"}), flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        main(nm)
