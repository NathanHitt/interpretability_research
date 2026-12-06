"""M6-P: what does 19n's MLP0 really read? L0H0 hard-points; its value content is split: token taken from offset nt,
position taken from offset np (independently). Compare network answers with the twin's table prediction
table[tok, tok[i-nt]] (which ignores where L0H0 looked). usage: python scripts/m6_mlp0_probe.py"""
import json, math, sys, torch, importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb)
torch.set_grad_enabled(False)
c, sd, cfg, toks = lb.i5.setup("19n"); M = lb.TLForward(sd, cfg); T = toks.shape[1]; L, H = M.L, M.H
CAUSAL = torch.tril(torch.ones(T, T, dtype=torch.bool)); E, Pp = sd["embed.W_E"], sd["pos_embed.W_pos"][:T]
def run(nt=None, np_=None, table=None, own_pos_from=None):
    x = E[toks] + Pp; B = toks.shape[0]; ar = torch.arange(T)
    for l in range(L):
        p = f"blocks.{l}."
        q = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_Q"]) + sd[p+"attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_K"]) + sd[p+"attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_V"]) + sd[p+"attn.b_V"]
        A = (torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])).masked_fill(~CAUSAL, float("-inf")).softmax(-1)
        ho = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", A, v), sd[p+"attn.W_O"])
        if l == 0 and nt is not None:
            it = (ar - nt).clamp(min=0); ip = (ar - np_).clamp(min=0)
            xin = E[toks[:, it]] + Pp[ip]                                     # what L0H0 reads: token from i-nt, position from i-np
            ho[:, :, 0] = (xin @ sd[p+"attn.W_V"][0] + sd[p+"attn.b_V"][0]) @ sd[p+"attn.W_O"][0]
        xm = x + ho.sum(2) + sd[p+"attn.b_O"]
        m = M.act(xm @ sd[p+"mlp.W_in"] + sd[p+"mlp.b_in"]) @ sd[p+"mlp.W_out"] + sd[p+"mlp.b_out"]
        if l == 0: rec_m = m
        if l == 0 and table is not None:
            m = table[toks * 100 + toks[:, (ar - nt).clamp(min=0)]]
        x = xm + m
    return M.logits(x)[:, 1:].argmax(-1), rec_m
prev = torch.cat([toks[:, :1], toks[:, :-1]], 1)
base, m0 = run(1, 1)
clean, _ = run()
key = (toks * 100 + prev).reshape(-1)
tab = torch.zeros(10000, m0.shape[-1]).index_add_(0, key, m0.reshape(-1, m0.shape[-1])) / torch.bincount(key, minlength=10000).float().clamp(min=1)[:, None]
print("hard L0H0 (1,1) vs clean network", round((base == clean).float().mean().item(), 4))
out = {}
for n in (2, 3, 5):
    twin, _ = run(n, 1, table=tab)                        # program prediction: only the pointed-at token matters
    for nt, np_ in ((n, n), (n, 1), (1, n)):
        net, _ = run(nt, np_)
        ch = twin != base
        r = dict(agree_with_twin_on_changed=round((net == twin)[ch].float().mean().item(), 4),
                 agree_with_twin_all=round((net == twin).float().mean().item(), 4), differs_from_unedited=round((net != base).float().mean().item(), 4))
        out[f"n={n} token from i-{nt}, position from i-{np_}"] = r
        print(f"n={n}: token from i-{nt}, position from i-{np_}:", r, flush=True)
json.dump(out, open(ROOT / "runs/M6/19n/mlp0_probe.json", "w"), indent=1)
