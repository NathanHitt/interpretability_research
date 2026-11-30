"""E005: are the extra (non-ground-truth) heads that the decompiler kept actually needed by the real model?

For each case, zero-ablate (and mean-ablate) each listed head's output in the ORIGINAL model, singly and in pairs,
and report sequence-level agreement with the unmodified model plus accuracy vs RASP labels.
Exhaustive when |vocab|^n <= 300k, else 50k sampled inputs.
usage: python scripts/head_necessity.py
"""
import itertools
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ibdecomp.cases import load_case  # noqa: E402

torch.set_grad_enabled(False)
# case -> (ground-truth heads, extra heads kept by the decompiled program); from E002 collection
CASES = {
    "14": ([(0, 0)], [(0, 3), (1, 3)]),
    "7": ([(0, 0)], [(0, 2), (0, 3)]),
    "19": ([(0, 0)], [(1, 1), (1, 2)]),
    "8": ([], [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]),
}


def setup(cid):
    c = load_case(cid)
    sd, cfg = c.load_ll()
    n = c.n_tokens
    if len(c.vocab) ** n <= 300_000:
        xs = [list(x) for x in itertools.product(c.vocab, repeat=n)]
    else:
        rng = random.Random(0)
        xs = [c.sample_input(rng) for _ in range(50_000)]
    bos = c.token_map.index("BOS")
    toks = torch.tensor([[bos] + [c.token_map.index(v) for v in x] for x in xs])
    return c, sd, cfg, xs, toks


def forward(sd, cfg, toks, override):
    act = {"gelu": F.gelu, "gelu_new": lambda z: F.gelu(z, approximate="tanh")}[cfg["act_fn"]]
    T = toks.shape[1]
    x = sd["embed.W_E"][toks] + sd["pos_embed.W_pos"][:T]
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for l in range(cfg["n_layers"]):
        p = f"blocks.{l}."
        q = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_Q"]) + sd[p + "attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_K"]) + sd[p + "attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_V"]) + sd[p + "attn.b_V"]
        s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])
        if cfg["attention_dir"] == "causal":
            s = s.masked_fill(~mask, float("-inf"))
        z = torch.einsum("bhqk,bkhe->bqhe", s.softmax(-1), v)
        out = torch.einsum("bqhe,hed->bqhd", z, sd[p + "attn.W_O"])
        for (ll, hh), mode in override.items():
            if ll == l:
                out[:, :, hh] = 0.0 if mode == "zero" else out[:, :, hh].mean(0, keepdim=True)
        x = x + out.sum(2) + sd[p + "attn.b_O"]
        x = x + act(x @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]
    return (x @ sd["unembed.W_U"] + sd["unembed.b_U"])[:, 1:].argmax(-1)


report = {}
for cid, (gt, extra) in CASES.items():
    c, sd, cfg, xs, toks = setup(cid)
    base = forward(sd, cfg, toks, {})
    print(f"== case {cid} ({c.description[:45]})  inputs={len(xs)}  GT heads {gt}  extra kept heads {extra}")
    sets = [[h] for h in gt + extra] + [extra] + ([gt + extra] if gt else [])
    report[cid] = {}
    for hs in sets:
        row = {}
        for mode in ("zero", "mean"):
            pred = forward(sd, cfg, toks, {h: mode for h in hs})
            row[mode] = round((pred == base).all(-1).float().mean().item(), 4)
        label = "+".join(f"L{l}H{h}" for l, h in hs) + (" (all extra)" if hs == extra and len(extra) > 1 else "")
        report[cid][label] = row
        print(f"   remove {label:28s} seq agreement with model: zero-ablate {row['zero']:.4f}   mean-ablate {row['mean']:.4f}")
json.dump(report, open(ROOT / "runs" / "E005_head_necessity.json", "w"), indent=1)
