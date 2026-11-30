"""H7 path test for ANY head: which upstream sources does a head's query/key need?

On the ORIGINAL InterpBench model (plain-torch forward), the residual stream entering layer L is the sum of
sources: token embedding, position embedding, each earlier head's output, each earlier MLP's output, and biases.
For a target head (L, H) we rebuild ONLY that head's query and key inputs with one source replaced (mean or zero
over the data; or for tok/pos, shuffled across positions), leaving its value path and the rest of the model intact.
Reports sequence accuracy vs RASP labels, agreement with the unmodified model, and how far the head's attention
moves (mean total-variation distance). Exhaustive when |vocab|^n <= 300k, else 50k sampled inputs.

usage: python scripts/h7_path_test_general.py <case> <layer> <head> [--sides qk|q|k] [--mode mean|zero]
"""
import argparse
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

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("layer", type=int)
ap.add_argument("head", type=int)
ap.add_argument("--sides", default="qk")
ap.add_argument("--mode", default="mean")
ap.add_argument("--none_policy", default="mask", help="mask: ignore RASP-None positions; model: score all non-BOS positions vs the model")
a = ap.parse_args()
torch.set_grad_enabled(False)
c = load_case(a.case)
sd, cfg = c.load_ll()
act = {"gelu": F.gelu, "gelu_new": lambda z: F.gelu(z, approximate="tanh"), "relu": F.relu}[cfg["act_fn"]]
L_, H_ = a.layer, a.head
n = c.n_tokens
vocab = c.vocab
if len(vocab) ** n <= 300_000:
    xs = [list(x) for x in itertools.product(vocab, repeat=n)]
    exhaustive = True
else:
    rng = random.Random(0)
    xs = [c.sample_input(rng) for _ in range(50_000)]
    exhaustive = False
bos = c.token_map.index("BOS")
toks = torch.tensor([[bos] + [c.token_map.index(v) for v in x] for x in xs])
B, T = toks.shape
gold = [c.label(x) for x in xs]
causal = cfg["attention_dir"] == "causal"
MASK = torch.tril(torch.ones(T, T, dtype=torch.bool))


def run(override_source=None):
    """override_source: name of a source to replace in the (L_,H_) query/key input. Returns (logits, attn of target)."""
    srcs = {"tok": sd["embed.W_E"][toks], "pos": sd["pos_embed.W_pos"][:T].unsqueeze(0).expand(B, T, -1)}
    bias = torch.zeros(cfg["d_model"])
    tgt_attn = None
    for l in range(cfg["n_layers"]):
        p = f"blocks.{l}."
        x = sum(srcs.values()) + bias
        heads = []
        for h in range(cfg["n_heads"]):
            qi = ki = x
            if l == L_ and h == H_ and override_source is not None:
                s_val = srcs[override_source]
                if a.mode == "mean" and override_source == "pos":
                    # position embeddings are identical across inputs: average over (non-BOS) positions instead
                    repl = s_val.clone()
                    repl[:, 1:] = s_val[:, 1:].mean(1, keepdim=True)
                elif a.mode == "mean":
                    repl = s_val.mean(0, keepdim=True).expand_as(s_val)
                elif a.mode == "zero":
                    repl = torch.zeros_like(s_val)
                elif a.mode == "shuffle":
                    perm = torch.randperm(B)
                    repl = s_val[perm]
                alt = x - s_val + repl
                qi = alt if "q" in a.sides else x
                ki = alt if "k" in a.sides else x
            q = qi @ sd[p + "attn.W_Q"][h] + sd[p + "attn.b_Q"][h]
            k = ki @ sd[p + "attn.W_K"][h] + sd[p + "attn.b_K"][h]
            v = x @ sd[p + "attn.W_V"][h] + sd[p + "attn.b_V"][h]
            s = (q @ k.transpose(-1, -2)) / math.sqrt(cfg["d_head"])
            if causal:
                s = s.masked_fill(~MASK, float("-inf"))
            att = s.softmax(-1)
            if l == L_ and h == H_:
                tgt_attn = att
            heads.append(att @ v @ sd[p + "attn.W_O"][h])
        for h in range(cfg["n_heads"]):
            srcs[f"L{l}H{h}"] = heads[h]
        bias = bias + sd[p + "attn.b_O"]
        x = sum(srcs.values()) + bias
        srcs[f"MLP{l}"] = act(x @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"]
        bias = bias + sd[p + "mlp.b_out"]
    x = sum(srcs.values()) + bias
    return x @ sd["unembed.W_U"] + sd["unembed.b_U"], tgt_attn


base_logits, base_attn = run()
base_pred = base_logits[:, 1:].argmax(-1)


def scores(lg):
    pred = lg[:, 1:].argmax(-1)
    agree_pos = (pred == base_pred).float().mean().item()
    agree_seq = (pred == base_pred).all(-1).float().mean().item()
    pl = pred.tolist()
    ok = 0
    for p_, g in zip(pl, gold):
        ok += all(c.out_values[pi] == gi for pi, gi in zip(p_, g) if gi is not None)
    return ok / B, agree_pos, agree_seq


sources = ["tok", "pos"] + [f"L{l}H{h}" for l in range(L_) for h in range(cfg["n_heads"])] + [f"MLP{l}" for l in range(L_)]
res = {}
acc0 = scores(base_logits)
print(f"case {a.case} head L{L_}H{H_}  sides={a.sides} mode={a.mode}  inputs={B} ({'exhaustive' if exhaustive else 'sampled'})")
print(f"  {'(none)':10s} seq-acc vs RASP {acc0[0]:.4f}")
for src in sources:
    lg, at = run(src)
    sa, ap_, as_ = scores(lg)
    tv = 0.5 * (at[:, 1:] - base_attn[:, 1:]).abs().sum(-1).mean().item()
    res[src] = dict(seq_acc_rasp=round(sa, 4), agree_pos=round(ap_, 4), agree_seq=round(as_, 4), attn_tv=round(tv, 4))
    flag = "  <-- NEEDED" if as_ < 0.95 else ""
    print(f"  remove {src:7s} seq-acc {sa:.4f}  agree-with-model (seq) {as_:.4f}  attention shift {tv:.3f}{flag}")
out = ROOT / "runs" / "E003" / f"h7g_case{a.case}_L{L_}H{H_}_{a.sides}_{a.mode}.json"
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(dict(case=a.case, layer=L_, head=H_, sides=a.sides, mode=a.mode, exhaustive=exhaustive, n=B, base_seq_acc=acc0[0], results=res), open(out, "w"), indent=1)
