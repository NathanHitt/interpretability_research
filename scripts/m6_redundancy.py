"""M6-R: attention edits on 19n with other layer-0 heads switched off on both sides (redundancy check)."""
"""M6-S: systematic edit suite on 19n (experiment_log M6-S). usage: python scripts/m6_edit_suite.py -> runs/M6/19n/suite.json"""
import json, math, sys, time, torch, importlib.util
from pathlib import Path
from scipy.stats import beta
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb)
torch.set_grad_enabled(False); t0 = time.perf_counter()
c, sd0, cfg, toks = lb.i5.setup("19n"); M = lb.TLForward(sd0, cfg); T = toks.shape[1]; L, H = M.L, M.H
NAMES = {0: "BOS", 2: "a", 3: "b", 4: "c"}
CAUSAL = torch.tril(torch.ones(T, T, dtype=torch.bool))

def pattern(fn):
    P = torch.zeros(T, T)
    for i in range(T): P[i, fn(i)] = 1
    return P

def forward(sd, tk, twin=None):
    """twin: None (network) or dict(P=[T,T] L0H0 pattern, table=[100*100, d]). returns answers [B, T-1], record"""
    x = sd["embed.W_E"][tk] + sd["pos_embed.W_pos"][:T]; rec = {}
    for l in range(L):
        p = f"blocks.{l}."
        q = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_Q"]) + sd[p+"attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_K"]) + sd[p+"attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_V"]) + sd[p+"attn.b_V"]
        A = (torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])).masked_fill(~CAUSAL, float("-inf")).softmax(-1)
        if twin is not None and l == 0: A[:, 0] = twin["P"]
        if l == 0: rec["ptr"] = tk.gather(1, A[:, 0].argmax(-1)); rec["A00"] = A[:, 0]
        ho = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", A, v), sd[p+"attn.W_O"])
        xm = x + ho.sum(2) + sd[p+"attn.b_O"]
        hid = M.act(xm @ sd[p+"mlp.W_in"] + sd[p+"mlp.b_in"]); m = hid @ sd[p+"mlp.W_out"] + sd[p+"mlp.b_out"]
        if l == 0:
            rec["hid"] = hid; rec["m0"] = m
            if twin is not None: m = twin["table"][tk * 100 + rec["ptr"]]
        x = xm + m
    return (x @ sd["unembed.W_U"] + sd["unembed.b_U"])[:, 1:].argmax(-1), rec

prev = torch.cat([toks[:, :1], toks[:, :-1]], 1); key = toks * 100 + prev
base_net, rec = forward(sd0, toks)
def means(x, key):
    tab = torch.zeros(100 * 100, x.shape[-1]).index_add_(0, key.reshape(-1), x.reshape(-1, x.shape[-1]))
    cnt = torch.bincount(key.reshape(-1), minlength=100 * 100).float(); return tab / cnt.clamp(min=1)[:, None], cnt
table, cnt = means(rec["m0"], key); hbar, _ = means(rec["hid"], key)
keys = torch.nonzero(cnt > 0).flatten().tolist()
P1 = pattern(lambda i: max(i - 1, 0))
base_twin, _ = forward(sd0, toks, dict(P=P1, table=table))
print("unedited twin vs network", (base_twin == base_net).float().mean().item(), "keys", len(keys), flush=True)
kname = lambda k_: f"({NAMES[k_ // 100]},{NAMES[k_ % 100]})"

def score(prog, net):
    ch = prog != base_twin
    return dict(effect=round(ch.float().mean().item(), 4),
                agree_changed=round((net == prog)[ch].float().mean().item(), 4) if ch.any() else None,
                agree_pos=round((net == prog).float().mean().item(), 4), agree_seq=round((net == prog).all(1).float().mean().item(), 4),
                n_changed=int(ch.sum()), n_agree_changed=int(((net == prog) & ch).sum()))

def compile_attention(P, steps=400):
    E = sd0["embed.W_E"]; Pp = sd0["pos_embed.W_pos"][:T]; tgt = P.argmax(-1)
    ws = {n_: sd0[f"blocks.0.attn.{n_}"][0].clone().requires_grad_(True) for n_ in ("W_Q", "W_K", "b_Q", "b_K")}
    opt = torch.optim.Adam(list(ws.values()), lr=0.01); tk = toks[:4000]
    with torch.enable_grad():
        for _ in range(steps):
            x = E[tk] + Pp
            s_ = ((x @ ws["W_Q"] + ws["b_Q"]) @ (x @ ws["W_K"] + ws["b_K"]).transpose(-1, -2)) / math.sqrt(cfg["d_head"])
            lp = s_.masked_fill(~CAUSAL, float("-inf")).log_softmax(-1)
            loss = -lp[:, torch.arange(1, T), tgt[1:]].mean(); opt.zero_grad(); loss.backward(); opt.step()
    sd = dict(sd0)
    for n_, w in ws.items():
        W = sd0[f"blocks.0.attn.{n_}"].clone(); W[0] = w.detach(); sd[f"blocks.0.attn.{n_}"] = W
    return sd

import itertools
def zero(sd, heads):
    sd = dict(sd); W = sd["blocks.0.attn.W_O"].clone()
    for h in heads: W[h] = 0
    sd["blocks.0.attn.W_O"] = W; return sd
out = {}
for nm, fn in [(f"look {n} back", (lambda n: lambda i: max(i - n, 0))(n)) for n in (2, 3, 5)] + [("look at BOS", lambda i: 0)]:
    P = pattern(fn); sdA = compile_attention(P)
    for off in [(), (1,), (3,), (1, 3), (1, 2, 3)]:
        prog = forward(zero(sd0, off), toks, dict(P=P, table=table))[0]; net = forward(zero(sdA, off), toks)[0]
        base_t = forward(zero(sd0, off), toks, dict(P=P1, table=table))[0]
        ch = prog != base_t
        r = dict(effect=round(ch.float().mean().item(), 4), agree_changed=round((net == prog)[ch].float().mean().item(), 4),
                 agree_pos=round((net == prog).float().mean().item(), 4), agree_seq=round((net == prog).all(1).float().mean().item(), 4))
        out[f"{nm} | off {off}"] = r; print(nm, "| also off: L0H" + ",".join(map(str, off)) if off else "| nothing else off", r, flush=True)
json.dump(out, open(ROOT / "runs/M6/19n/redundancy.json", "w"), indent=1)
