"""E006: is a layer-0 head in E* (interchange-relevant)? Formal test from notes/investigations.md (G3/G4).

Head h is relevant iff there exist an input x and an interchange intervention sigma (layer-0 heads given their outputs on
donor inputs) such that the answer with h swapped differs from the answer with h left unswapped (all else equal).
For each head h and each context C (set of OTHER layer-0 heads that are also swapped), over all inputs x and several
random donor draws, we count sequences where swapping h changes the answer.
usage: python scripts/interchange_relevance.py <planted|case dir name> [--draws 5]
       e.g. 24pa50  (external/hf/planted/24pa50)   or  24  (original case)
"""
import itertools
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ibdecomp.cases import HF_DIR, load_case  # noqa: E402

torch.set_grad_enabled(False)
name = sys.argv[1]
draws = int(sys.argv[sys.argv.index("--draws") + 1]) if "--draws" in sys.argv else 5
cid = "".join(ch for ch in name if ch.isdigit())[:2] if not name.isdigit() else name
cid = "24" if name.startswith("24") else cid
c = load_case(cid)
sd, cfg = c.load_ll()
if not name.isdigit():
    sd = torch.load(HF_DIR / "planted" / name / "ll_model.pth", map_location="cpu", weights_only=True)
xs = [list(x) for x in itertools.product(c.vocab, repeat=c.n_tokens)]
toks = torch.tensor([[c.token_map.index("BOS")] + [c.token_map.index(v) for v in x] for x in xs])
B, T = toks.shape
H = cfg["n_heads"]
mask = torch.tril(torch.ones(T, T, dtype=torch.bool))


def layer0_head_outputs():
    x = sd["embed.W_E"][toks] + sd["pos_embed.W_pos"][:T]
    p = "blocks.0."
    q = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_Q"]) + sd[p + "attn.b_Q"]
    k = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_K"]) + sd[p + "attn.b_K"]
    v = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_V"]) + sd[p + "attn.b_V"]
    s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])
    if cfg["attention_dir"] == "causal":
        s = s.masked_fill(~mask, float("-inf"))
    z = torch.einsum("bhqk,bkhe->bqhe", s.softmax(-1), v)
    return x, torch.einsum("bqhe,hed->bqhd", z, sd[p + "attn.W_O"])  # [B,T,H,d]


X0, OUT0 = layer0_head_outputs()


def answers(head_out):
    """Run the model from layer 0's head outputs onward."""
    act = {"gelu": F.gelu, "gelu_new": lambda z: F.gelu(z, approximate="tanh")}[cfg["act_fn"]]
    x = X0 + head_out.sum(2) + sd["blocks.0.attn.b_O"]
    x = x + act(x @ sd["blocks.0.mlp.W_in"] + sd["blocks.0.mlp.b_in"]) @ sd["blocks.0.mlp.W_out"] + sd["blocks.0.mlp.b_out"]
    for l in range(1, cfg["n_layers"]):
        p = f"blocks.{l}."
        q = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_Q"]) + sd[p + "attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_K"]) + sd[p + "attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_V"]) + sd[p + "attn.b_V"]
        s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])
        if cfg["attention_dir"] == "causal":
            s = s.masked_fill(~mask, float("-inf"))
        z = torch.einsum("bhqk,bkhe->bqhe", s.softmax(-1), v)
        x = x + torch.einsum("bqhe,hed->bqd", z, sd[p + "attn.W_O"]) + sd[p + "attn.b_O"]
        x = x + act(x @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]
    return (x @ sd["unembed.W_U"] + sd["unembed.b_U"])[:, 1:].argmax(-1)


res = {}
for h in range(H):
    others = [o for o in range(H) if o != h]
    contexts = [()] + [(o,) for o in others] + [tuple(others)]
    worst = 0.0
    per = {}
    for ctx in contexts:
        diff = 0.0
        for d in range(draws):
            g = torch.Generator().manual_seed(1000 * h + 17 * d + len(ctx))
            donors = {hh: torch.randperm(B, generator=g) for hh in (h,) + ctx}
            out_ctx = OUT0.clone()
            for hh in ctx:
                out_ctx[:, :, hh] = OUT0[donors[hh], :, hh]
            a_without = answers(out_ctx)  # h left unswapped
            out_with = out_ctx.clone()
            out_with[:, :, h] = OUT0[donors[h], :, h]
            a_with = answers(out_with)
            diff += (a_with != a_without).any(-1).float().mean().item() / draws
        key = "alone" if not ctx else "with " + "+".join(f"L0H{o}" for o in ctx)
        per[key] = round(diff, 4)
        worst = max(worst, diff)
    res[f"L0H{h}"] = dict(relevant=worst > 0, max_frac_changed=round(worst, 4), contexts=per)
    print(f"L0H{h}: {'RELEVANT' if worst > 0 else 'not relevant'}  (max share of sequences whose answer changes: {worst:.4f})")
    for k, v in per.items():
        print(f"     swap L0H{h} {k:22s}: {v:.4f}")
out = ROOT / "runs" / "E006" / f"interchange_relevance_{name}.json"
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
