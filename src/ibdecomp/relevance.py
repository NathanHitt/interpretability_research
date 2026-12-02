"""Head-level single-swap relevance with a tolerance — the pipeline's relevance checker.

Design decisions (see notes/pipeline.md):
  * EXACT verdicts by interchange interventions (swap a head's output with its value on a donor input), never by
    attribution alone — S1 showed attribution cannot certify irrelevance (notes/speedups, S1).
  * FAST: cache the clean residual stream and per-head outputs once, recompute only from the swapped layer onward,
    batch over inputs, and stop as soon as the verdict is decided — S2 showed identical verdicts, 1.2-25x faster.
  * TOLERANCE: a head is relevant iff its swap changes the answer on MORE than `delta` of (input, donor) pairs
    (main project, "Relevance tolerance"; motivated by S1/S2 case 2 where 13/16 heads flip only 0.02-0.4% of inputs).
    Early exit: relevant as soon as flips exceed delta * total; irrelevant only after the full sweep.
  * ORDERING: heads are checked in decreasing attribution score (cheap: one backward per batch), so relevant heads are
    confirmed early; the order never changes any verdict.
Works on InterpBench TransformerLens weights via a plain-torch forward (no LayerNorm models).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class TLForward:
    """Plain-torch forward of an InterpBench (no-LayerNorm) TransformerLens model with per-head access."""

    def __init__(self, sd, cfg, device="cpu"):
        self.sd = {k: v.to(device) for k, v in sd.items()}
        self.cfg, self.device = cfg, device
        self.L, self.H = cfg["n_layers"], cfg["n_heads"]
        self.act = {"gelu": F.gelu, "gelu_new": lambda z: F.gelu(z, approximate="tanh")}[cfg["act_fn"]]
        self.causal = cfg["attention_dir"] == "causal"
        self.ablate = {}   # {("head", l, h) | ("mlp", l): constant [1,1,d]} held fixed everywhere (context ablation)

    def heads(self, l, x):
        sd, p, T = self.sd, f"blocks.{l}.", x.shape[1]
        q = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_Q"]) + sd[p + "attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_K"]) + sd[p + "attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_V"]) + sd[p + "attn.b_V"]
        s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(self.cfg["d_head"])
        if self.causal:
            s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)), float("-inf"))
        z = torch.einsum("bhqk,bkhe->bqhe", s.softmax(-1), v)
        out = torch.einsum("bqhe,hed->bqhd", z, sd[p + "attn.W_O"])
        for key, vec in self.ablate.items():
            if key[0] == "head" and key[1] == l:
                out[:, :, key[2]] = vec.view(1, 1, -1)
        return out

    def finish_layer(self, l, x, ho):
        sd, p = self.sd, f"blocks.{l}."
        x = x + ho.sum(2) + sd[p + "attn.b_O"]
        if ("mlp", l) in self.ablate:
            return x + self.ablate[("mlp", l)].view(1, 1, -1)
        return x + self.act(x @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]

    def embed(self, toks):
        return self.sd["embed.W_E"][toks] + self.sd["pos_embed.W_pos"][: toks.shape[1]]

    def logits(self, x):
        return x @ self.sd["unembed.W_U"] + self.sd["unembed.b_U"]

    def run_from(self, l0, x):
        for l in range(l0, self.L):
            x = self.finish_layer(l, x, self.heads(l, x))
        return self.logits(x)


def head_relevance(sd, cfg, toks, delta=0.01, n_donors=5, chunk=4096, seed=0, device="cpu", order_by_attribution=True):
    """Returns {(l, h): dict(relevant, change_frac_lower_bound, exact_frac or None, attribution)} plus the check order.

    change_frac is exact when the sweep completed (irrelevant heads, or relevant heads when delta < 0), else a lower
    bound at the moment the head was confirmed relevant (early exit)."""
    M = TLForward(sd, cfg, device)
    toks = toks.to(device)
    N = toks.shape[0]
    g = torch.Generator().manual_seed(seed)
    perms = [torch.randperm(N, generator=g).to(device) for _ in range(n_donors)]
    total = N * n_donors
    heads = [(l, h) for l in range(M.L) for h in range(M.H)]
    with torch.no_grad():
        resid_pre, head_out = [], []
        x = M.embed(toks)
        for l in range(M.L):
            resid_pre.append(x)
            ho = M.heads(l, x)
            head_out.append(ho)
            x = M.finish_layer(l, x, ho)
        base = M.logits(x)[:, 1:].argmax(-1)

    attribution = {hd: 0.0 for hd in heads}
    if order_by_attribution:  # EAP-style score: |(a(x') - a(x)) . dM/da|, M = sum of top-1 minus top-2 logit margins
        for i in range(0, N, chunk):
            idx = torch.arange(i, min(i + chunk, N), device=device)
            x = M.embed(toks[idx])
            outs = []
            for l in range(M.L):
                ho = M.heads(l, x).detach().requires_grad_(True)
                outs.append(ho)
                x = M.finish_layer(l, x, ho)
            top2 = M.logits(x)[:, 1:].topk(2, -1).values
            grads = torch.autograd.grad((top2[..., 0] - top2[..., 1]).sum(), outs)
            with torch.no_grad():
                for (l, h) in heads:
                    for perm in perms:
                        diff = head_out[l][perm[idx]][:, :, h] - head_out[l][idx][:, :, h]
                        attribution[(l, h)] += (diff * grads[l][:, :, h]).sum((-1, -2)).abs().sum().item() / total
    order = sorted(heads, key=lambda hd: -attribution[hd]) if order_by_attribution else heads

    out = {}
    with torch.no_grad():
        for (l, h) in order:
            flips, seen, decided = 0, 0, False
            for perm in perms:
                for i in range(0, N, chunk):
                    idx = torch.arange(i, min(i + chunk, N), device=device)
                    ho = head_out[l][idx].clone()
                    ho[:, :, h] = head_out[l][perm[idx]][:, :, h]
                    xx = M.finish_layer(l, resid_pre[l][idx], ho)
                    lg = M.run_from(l + 1, xx)
                    flips += (lg[:, 1:].argmax(-1) != base[idx]).any(-1).sum().item()
                    seen += len(idx)
                    if delta >= 0 and flips > delta * total:
                        decided = True
                        break
                if decided:
                    break
            out[(l, h)] = dict(relevant=flips > delta * total, change_frac=flips / total if not decided else None,
                               change_frac_lower_bound=flips / total, attribution=attribution[(l, h)], swaps_evaluated=seen)
    return out, order
