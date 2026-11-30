"""E004 / X4: plant known redundant mechanisms into a real SIIT model, so the true answer is known in advance.

Base: case 24 (first occurrence). Its circuit head L0H0 matches on equal TOKENS (E003a); heads L0H1-3 are inert
(SIIT). Variants (head L0H1 is overwritten, both heads' W_O halved so the summed head output stays ~unchanged):
  pc : planted copy        - L0H1 := exact copy of L0H0.            Truth: two identical heads, either suffices (OR).
  pa : planted alternative - L0H1 := position-only "attend to self" head (Tracr's documented mechanism),
                             value/output copied from L0H0.         Truth: token-match OR position-match.
Writes external/hf/planted/24<variant>/ll_model.pth (+ cfg) and prints verification:
accuracy vs RASP, agreement with the original model, attention of the planted head, and head-level necessity
(mean-ablate each head's output separately and jointly) over all 3^9 inputs.

usage: python scripts/plant.py
"""
import itertools
import json
import math
import pickle
import sys
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ibdecomp.cases import HF_DIR, load_case  # noqa: E402

torch.set_grad_enabled(False)
CID, H0, HP = "24", 0, 1
c = load_case(CID)
sd0, cfg = c.load_ll()
xs = [list(x) for x in itertools.product(c.vocab, repeat=c.n_tokens)]
bos = c.token_map.index("BOS")
toks = torch.tensor([[bos] + [c.token_map.index(v) for v in x] for x in xs])
gold = [c.label(x) for x in xs]
T = toks.shape[1]


def forward(sd, head_override=None):
    """head_override: {(layer, head): 'mean'} replaces that head's output (z @ W_O) by its mean over the data."""
    x = sd["embed.W_E"][toks] + sd["pos_embed.W_pos"][:T]
    attn0 = None
    for l in range(cfg["n_layers"]):
        p = f"blocks.{l}."
        q = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_Q"]) + sd[p + "attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_K"]) + sd[p + "attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_V"]) + sd[p + "attn.b_V"]
        s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])
        s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        a = s.softmax(-1)
        if l == 0:
            attn0 = a
        z = torch.einsum("bhqk,bkhe->bqhe", a, v)
        out = torch.einsum("bqhe,hed->bqhd", z, sd[p + "attn.W_O"])  # per-head outputs
        for (ll, hh), mode in (head_override or {}).items():
            if ll == l and mode == "mean":
                out[:, :, hh] = out[:, :, hh].mean(0, keepdim=True)
            elif ll == l and mode == "zero":
                out[:, :, hh] = 0.0
        x = x + out.sum(2) + sd[p + "attn.b_O"]
        x = x + F.gelu(x @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]
    return x @ sd["unembed.W_U"] + sd["unembed.b_U"], attn0


def seq_acc(logits):
    pred = logits[:, 1:].argmax(-1).tolist()
    ok = 0
    for p_, g in zip(pred, gold):
        ok += all(c.out_values[pi] == gi for pi, gi in zip(p_, g) if gi is not None)
    return ok / len(gold)


base_logits, _ = forward(sd0)
base_pred = base_logits[:, 1:].argmax(-1)


def plant_copy(sd, scale=0.5):
    p = "blocks.0.attn."
    for key in ["W_Q", "W_K", "W_V", "b_Q", "b_K", "b_V", "W_O"]:
        sd[p + key][HP] = sd[p + key][H0].clone()
    sd[p + "W_O"][H0] *= scale
    sd[p + "W_O"][HP] *= scale
    return sd


def plant_alternative(sd, sharp=60.0, scale=0.5):
    """L0H1 attends to itself using POSITION ONLY: key score ~ increasing in key position, constant query, causal mask
    => self is the most recent allowed key. Key direction u is orthogonal to all token embeddings (no token info)."""
    p = "blocks.0.attn."
    d, dh = cfg["d_model"], cfg["d_head"]
    E = sd["embed.W_E"]  # [V, d] includes BOS / PAD rows
    Ue, Se, _ = torch.linalg.svd(E.T, full_matrices=True)  # columns span R^d
    r = int((Se > 1e-6 * Se.max()).sum())
    comp = Ue[:, r:]  # basis of the complement of the token-embedding span
    P = sd["pos_embed.W_pos"][:T]  # [T, d]
    target = torch.arange(T, dtype=torch.float32)
    A_ = P @ comp  # [T, d-r]
    w = torch.linalg.lstsq(A_, (target - target.mean()).unsqueeze(1)).solution.squeeze(1)
    u = comp @ w  # direction with p_j . u ~ j - mean, and E . u = 0
    fit = P @ u
    assert torch.all(fit[1:] - fit[:-1] > 0.2), f"position fit not monotone: {fit}"
    sd[p + "W_Q"][HP] = 0.0
    sd[p + "b_Q"][HP] = 0.0
    sd[p + "b_Q"][HP][0] = sharp
    sd[p + "W_K"][HP] = 0.0
    sd[p + "W_K"][HP][:, 0] = u
    sd[p + "b_K"][HP] = 0.0
    for key in ["W_V", "b_V", "W_O"]:
        sd[p + key][HP] = sd[p + key][H0].clone()
    sd[p + "W_O"][H0] *= scale
    sd[p + "W_O"][HP] *= scale
    return sd


report = {}
SCALES = [float(a) for a in sys.argv[1:]] or [0.5]
for scale in SCALES:
  for name, fn in [("pc", plant_copy), ("pa", plant_alternative)]:
    name = f"{name}{int(round(scale * 100))}"
    sd = fn(deepcopy(sd0), scale=scale)
    lg, attn0 = forward(sd)
    agree = (lg[:, 1:].argmax(-1) == base_pred).float().mean().item()
    self_mass = torch.stack([attn0[:, HP, i, i] for i in range(1, T)]).mean().item()
    nec = {
        "none": seq_acc(lg),
        f"ablate L0H{H0}": seq_acc(forward(sd, {(0, H0): "mean"})[0]),
        f"ablate L0H{HP} (planted)": seq_acc(forward(sd, {(0, HP): "mean"})[0]),
        "ablate both": seq_acc(forward(sd, {(0, H0): "mean", (0, HP): "mean"})[0]),
        f"ZERO L0H{H0}": seq_acc(forward(sd, {(0, H0): "zero"})[0]),
        f"ZERO L0H{HP} (planted)": seq_acc(forward(sd, {(0, HP): "zero"})[0]),
        "ZERO both": seq_acc(forward(sd, {(0, H0): "zero", (0, HP): "zero"})[0]),
    }
    report[name] = dict(agree_with_original=agree, planted_head_self_attention=self_mass, seq_acc=nec)
    print(f"== {name}: argmax agreement with original {agree:.4f}; planted head mean self-attention {self_mass:.3f}")
    for k_, v_ in nec.items():
        print(f"   seq-acc {k_:28s} {v_:.4f}")
    d = HF_DIR / "planted" / f"{CID}{name}"
    d.mkdir(parents=True, exist_ok=True)
    torch.save(sd, d / "ll_model.pth")
    pickle.dump(cfg, open(d / "ll_model_cfg.pkl", "wb"))

json.dump(report, open(ROOT / "runs" / "E004_planted_verification.json", "w"), indent=1)
