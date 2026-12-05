"""Localize a failing q/k test in the NETWORK: under 'L0H0 query position := its mean', mean-ablate (global mean over
inputs x positions of the clean output) each component, or each component's direct route to the output, and measure how
often the network's answer changes. Components the network relies on ONLY under the intervention are candidates for
what the program lacks. usage: python scripts/m4_qgap_localize.py 14"""
import math, sys, torch, importlib.util
from pathlib import Path
ARGS = sys.argv[1:]
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb)
torch.set_grad_enabled(False)
c, sd, cfg, toks = lb.i5.setup(ARGS[0]); M = lb.TLForward(sd, cfg); T = toks.shape[1]; L, H = M.L, M.H
Pp = sd["pos_embed.W_pos"][:T]; mean_pos = Pp[1:].mean(0)        # mean over real positions (inputs x positions)

def run(tk, qpos_mean=False, ablate=None, means=None, record=False):
    x = M.embed(tk); rec = {}; resid_parts = {}
    for l in range(L):
        p = f"blocks.{l}."
        xq = x.unsqueeze(2).expand(-1, -1, H, -1).clone()
        if qpos_mean and l == 0: xq[:, :, 0] = x - Pp + mean_pos
        q = torch.einsum("bphd,hde->bphe", xq, sd[p+"attn.W_Q"]) + sd[p+"attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_K"]) + sd[p+"attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_V"]) + sd[p+"attn.b_V"]
        s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])
        if M.causal: s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        A = s.softmax(-1); rec[f"A{l}"] = A
        ho = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", A, v), sd[p+"attn.W_O"])
        for h in range(H):
            rec[("head", l, h)] = ho[:, :, h].clone()
            if ablate == ("head", l, h): ho[:, :, h] = means[("head", l, h)]
        xm = x + ho.sum(2) + sd[p+"attn.b_O"]
        m = M.act(xm @ sd[p+"mlp.W_in"] + sd[p+"mlp.b_in"]) @ sd[p+"mlp.W_out"] + sd[p+"mlp.b_out"]
        rec[("mlp", l)] = m.clone()
        if ablate == ("mlp", l): m = means[("mlp", l)].expand_as(m)
        x = xm + m
    return M.logits(x)[:, 1:].argmax(-1), rec

clean, rc = run(toks, record=True)
means = {k: v[:, 1:].mean((0, 1)) for k, v in rc.items() if isinstance(k, tuple)}
iv, ri = run(toks, qpos_mean=True)
print("intervention changes network answers at", round((iv != clean).float().mean().item(), 4), "of positions")
tv = ((ri["A0"][:, 0] - rc["A0"][:, 0]).abs().sum(-1) / 2)[:, 1:].mean().item()
print("L0H0 attention change (TV) under the intervention", round(tv, 3))
print("component | answers changed by mean-ablating it: clean | under intervention")
comps = [("head", l, h) for l in range(L) for h in range(H)] + [("mlp", l) for l in range(L)]
for cp in comps:
    a_c, _ = run(toks, ablate=cp, means=means); a_i, _ = run(toks, qpos_mean=True, ablate=cp, means=means)
    print(f"  {cp}: {(a_c != clean).float().mean().item():.4f} | {(a_i != iv).float().mean().item():.4f}")
# where does the L0H0 attention go under the intervention? (by relative offset, averaged)
for nm, A in (("clean", rc["A0"][:, 0]), ("intervened", ri["A0"][:, 0])):
    print(nm, "L0H0 attention: BOS", round(A[:, 1:, 0].mean().item(), 3), "self", round(torch.diagonal(A, dim1=1, dim2=2)[:, 1:].mean().item(), 3))
print("max |dA| L0H0", (ri["A0"][:, 0] - rc["A0"][:, 0]).abs().max().item())
for k in [("head", 0, h) for h in range(H)] + [("mlp", 0)] + [("head", 1, h) for h in range(H)] + [("mlp", 1)]:
    print(k, "max |d out|", round((ri[k] - rc[k]).abs().max().item(), 5), "rel", round(((ri[k] - rc[k]).norm() / rc[k].norm()).item(), 5))
print("clean answer hist", torch.bincount(clean.flatten(), minlength=10).tolist())
print("interv answer hist", torch.bincount(iv.flatten(), minlength=10).tolist())
print("BOS row L0 q shape check", (ri["A0"] - rc["A0"]).abs().amax((0, 2, 3)).tolist())
# knife-edge check: clean logit margin (answer logit - runner-up) per true count, and L0H0 output shift per count
x = M.embed(toks)
lg = None
def logits(tk, qpos_mean=False):
    global lg
    import types
    return None
cnt = (toks[:, 1:] == 2).sum(1)
def margins(qpos):
    xx = M.embed(toks)
    for l in range(L):
        p = f"blocks.{l}."
        xq = xx.unsqueeze(2).expand(-1, -1, H, -1).clone()
        if qpos and l == 0: xq[:, :, 0] = xx - Pp + mean_pos
        q = torch.einsum("bphd,hde->bphe", xq, sd[p+"attn.W_Q"]) + sd[p+"attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", xx, sd[p+"attn.W_K"]) + sd[p+"attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", xx, sd[p+"attn.W_V"]) + sd[p+"attn.b_V"]
        A = (torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])).softmax(-1)
        ho = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", A, v), sd[p+"attn.W_O"])
        xm = xx + ho.sum(2) + sd[p+"attn.b_O"]
        xx = xm + M.act(xm @ sd[p+"mlp.W_in"] + sd[p+"mlp.b_in"]) @ sd[p+"mlp.W_out"] + sd[p+"mlp.b_out"]
    z = M.logits(xx)[:, 1:]; top2 = z.topk(2, -1).values
    return (top2[..., 0] - top2[..., 1]), z
mc, zc = margins(False); mi, zi = margins(True)
for n in range(10):
    sel = cnt == n
    if sel.any():
        print(f"count {n}: clean margin median {mc[sel].median().item():9.2f}  min {mc[sel].min().item():9.2f} | "
              f"logit shift under intervention (max over classes, median) {(zi - zc)[sel].abs().amax(-1).median().item():9.2f}")
