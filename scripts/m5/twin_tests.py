"""M5-E: rewritten twin vs original network under interventions (see experiment_log M5-E).
usage: python scripts/m5/twin_tests.py 103|19n -> runs/M5/<model>/twin_tests.json"""
import json, math, sys, torch, importlib.util
from pathlib import Path
ARGS = sys.argv[1:]
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb)
torch.set_grad_enabled(False)
name = ARGS[0]; TOL = 0.9
c, sd, cfg, alltoks = lb.i5.setup(name); M = lb.TLForward(sd, cfg); T = alltoks.shape[1]
g = torch.Generator().manual_seed(0); idx = torch.randperm(alltoks.shape[0], generator=g)
toks = alltoks[idx[:3000]]; donors = alltoks[idx[3000:6000]]
pos_all = torch.arange(T)
W_E = sd["embed.W_E"]

def forward(tk, twin, iv=None, donor_out=None, means=None, tables=None):
    """returns answers and per-component outputs. iv: ('swap', kind, l, h) | ('delete', kind, l, h) | ('value', l, h, c)"""
    x = M.embed(tk); B = tk.shape[0]; outs = {}; prev = None
    for l in range(M.L):
        p = f"blocks.{l}."
        q = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_Q"]) + sd[p+"attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_K"]) + sd[p+"attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_V"]) + sd[p+"attn.b_V"]
        s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])
        if M.causal: s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        A = s.softmax(-1)
        if twin:
            for (l_, h_), P in tables["att"].items():
                if l_ == l: A[:, h_] = P.expand(B, T, T)
        ho = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", A, v), sd[p+"attn.W_O"])
        att_tok = {h: tk.gather(1, A[:, h].argmax(-1)) for h in range(M.H)}   # token each head points at
        if iv and iv[0] == "value" and iv[1] == l:
            h = iv[2]; u = lambda t: (W_E[t] @ sd[p+"attn.W_V"][h]) @ sd[p+"attn.W_O"][h]
            cur = A[:, h] @ ((W_E[tk] @ sd[p+"attn.W_V"][h]) @ sd[p+"attn.W_O"][h])
            w = A[:, h, :, 0:1]; ho[:, :, h] += w * u(tk[0, 0]) + (1 - w) * u(iv[3]) - cur
            att_tok[h] = torch.full_like(tk, iv[3])
        if iv and iv[1] == "head" and iv[2] == l:
            h = iv[3]
            if iv[0] == "swap":
                ho[:, :, h] = donor_out[("head", l, h)]; att_tok[h] = donor_out[("ptr", l, h)]
            else:
                ho[:, :, h] = means[("head", l, h)]; att_tok[h] = None
        for h in range(M.H):
            outs[("head", l, h)] = ho[:, :, h].clone(); outs[("ptr", l, h)] = att_tok[h]
        xm = x + ho.sum(2) + sd[p+"attn.b_O"]
        m = M.act(xm @ sd[p+"mlp.W_in"] + sd[p+"mlp.b_in"]) @ sd[p+"mlp.W_out"] + sd[p+"mlp.b_out"]
        if twin and l in tables["mlp"]:
            kind, tab = tables["mlp"][l]
            if kind == "pos":
                m = tab[pos_all].expand(B, T, -1).clone()
            elif kind == "const":
                m = tab.expand(B, T, -1).clone()
            elif kind == "tok_prev":
                ptr = att_tok[0]
                if ptr is None:
                    raise ValueError("inexpressible")
                m = tab[tk * 100 + ptr]
        if iv and iv[1] == "mlp" and iv[2] == l:
            m = donor_out[("mlp", l)] if iv[0] == "swap" else means[("mlp", l)].expand_as(m)
        outs[("mlp", l)] = m.clone()
        x = xm + m
    return M.logits(x)[:, 1:].argmax(-1), outs

# ---- build the twin's tables from the network's clean behaviour on ALL inputs
_, full = forward(alltoks, False)
tables = dict(att={}, mlp={})
def mean_by(m, key, n):
    d = m.shape[-1]; tab = torch.zeros(n, d).index_add_(0, key.reshape(-1), m.reshape(-1, d))
    cnt = torch.bincount(key.reshape(-1), minlength=n).float().clamp(min=1); return tab / cnt[:, None]
P_ = lambda f: torch.stack([torch.nn.functional.one_hot(torch.tensor(f(i)), T).float() for i in range(T)])
if name == "103":
    partner = lambda i: i if (i == T - 1 or i == 0) else (i + 1 if i % 2 == 1 else i - 1)
    for h in range(M.H): tables["att"][(2, h)] = P_(partner)
    posk = pos_all.expand_as(alltoks)
    tables["mlp"][0] = ("pos", mean_by(full[("mlp", 0)], posk, T)); tables["mlp"][1] = ("pos", mean_by(full[("mlp", 1)], posk, T))
    tables["mlp"][2] = ("const", full[("mlp", 2)].reshape(-1, full[("mlp", 2)].shape[-1]).mean(0))
elif name == "19n":
    tables["att"][(0, 0)] = P_(lambda i: max(i - 1, 0))
    prev = torch.cat([alltoks[:, :1], alltoks[:, :-1]], 1)
    tables["mlp"][0] = ("tok_prev", mean_by(full[("mlp", 0)], alltoks * 100 + prev, 100 * 100))

import os
for d in os.environ.get("DROP", "").split(","):
    if d.startswith("mlp"): tables["mlp"].pop(int(d[3:]), None)
    if d == "att": tables["att"].clear()
TAG = os.environ.get("DROP", "").replace(",", "_")
def means_of(twin):
    _, o = forward(alltoks[:5000], twin, tables=tables)
    return {k: v.mean(0) if k[0] == "head" else v.mean((0, 1)) for k, v in o.items() if k[0] in ("head", "mlp")}
means = {False: means_of(False), True: means_of(True)}
comps = [("head", l, h) for l in range(M.L) for h in range(M.H)] + [("mlp", l) for l in range(M.L)]
tests = [("clean",)] + [("swap",) + c_ for c_ in comps] + [("delete",) + c_ for c_ in comps] + \
        [("value", 0, h, t) for h in range(M.H) for t in sorted(set(alltoks[:, 1:].flatten().tolist()))]
res = {}
for iv in tests:
    row = {}
    try:
        ans = {}
        for twin in (False, True):
            dout = forward(donors, twin, tables=tables)[1] if iv[0] == "swap" else None
            ans[twin] = forward(toks, twin, None if iv[0] == "clean" else iv, dout, means[twin], tables)[0]
        row = dict(pos=round((ans[0] == ans[1]).float().mean().item(), 4), seq=round((ans[0] == ans[1]).all(1).float().mean().item(), 4))
    except ValueError:
        row = dict(out_of_scope=True)
    res[" ".join(map(str, iv))] = row
scored = {k: v for k, v in res.items() if "pos" in v}
fails = {k: v for k, v in scored.items() if v["pos"] < TOL}
print(name, "DROP=" + TAG, "tests", len(res), "scored", len(scored), "passing", len(scored) - len(fails), "out of scope", len(res) - len(scored))
print(" clean:", res["clean"])
for k, v in fails.items(): print(" FAIL", k, v)
out = ROOT / "runs/M5" / name; out.mkdir(parents=True, exist_ok=True)
json.dump(dict(model=name, tol=TOL, tests=res), open(out / f"twin_tests{'_no_' + TAG if TAG else ''}.json", "w"), indent=1)
