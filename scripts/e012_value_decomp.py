"""E012e: decompose a network head's output by the SOURCE of its value input (exact for no-LN models) and report the
spread (variance across inputs of class-centred logits, direct path through W_U) of each part and of the total.
If the part the program keeps varies much more than the total, the network cancels it with parts the program dropped.
usage: e012_value_decomp.py <model> <layer> <head>"""
import importlib.util, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("i5", ROOT / "scripts" / "i5_head_consistency.py")
i5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(i5)
from ibdecomp.relevance import TLForward
torch.set_grad_enabled(False)
name, L, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
c, sd, cfg, toks = i5.setup(name); M = TLForward(sd, cfg); N, T = toks.shape
def cvar(z):
    z = z - z.mean(-1, keepdim=True); return z[:, 1:].var(0).sum(-1).mean().item()
srcs = {"token emb": sd["embed.W_E"][toks], "position emb": sd["pos_embed.W_pos"][:T].expand(N, -1, -1)}
x = M.embed(toks)
for l in range(L + 1):
    ho = M.heads(l, x)
    if l == L: break
    for h in range(M.H): srcs[f"L{l}H{h}"] = ho[:, :, h]
    srcs[f"L{l} attn bias"] = sd[f"blocks.{l}.attn.b_O"].expand(N, T, -1)
    xm = x + ho.sum(2) + sd[f"blocks.{l}.attn.b_O"]
    mlp = M.act(xm @ sd[f"blocks.{l}.mlp.W_in"] + sd[f"blocks.{l}.mlp.b_in"]) @ sd[f"blocks.{l}.mlp.W_out"] + sd[f"blocks.{l}.mlp.b_out"]
    srcs[f"MLP{l}"] = mlp; x = xm + mlp
p = f"blocks.{L}."
import math
q = x @ sd[p + "attn.W_Q"][H] + sd[p + "attn.b_Q"][H]; k = x @ sd[p + "attn.W_K"][H] + sd[p + "attn.b_K"][H]
s = q @ k.transpose(-1, -2) / math.sqrt(cfg["d_head"])
if M.causal: s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
A = s.softmax(-1); WV, WO, WU = sd[p + "attn.W_V"][H], sd[p + "attn.W_O"][H], sd["unembed.W_U"]
parts = {n_: (A @ (a @ WV)) @ WO @ WU for n_, a in srcs.items()}
parts["value bias"] = (sd[p + "attn.b_V"][H] @ WO @ WU).expand(N, T, -1)
tot = sum(parts.values()); ref = ho[:, :, H] @ WU
assert ((tot - ref).norm() / ref.norm()).item() < 1e-4
res = dict(model=name, head=f"L{L}H{H}", total=round(cvar(tot), 3), parts={k_: round(cvar(v), 3) for k_, v in parts.items()},
           output_logit_spread=round(cvar(M.run_from(0, M.embed(toks))), 1))
json.dump(res, open(ROOT / "runs" / "E012" / f"valuedecomp_{name}_L{L}H{H}.json", "w"), indent=1)
print(json.dumps(res))
