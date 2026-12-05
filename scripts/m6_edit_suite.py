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

res = dict(T=[], A=[], Z=[])
# ---- T: table rows
Hm = hbar[keys]; Hp = torch.linalg.pinv(Hm)
for k_ in keys:
    for k2 in keys:
        if k2 == k_: continue
        tab = table.clone(); tab[k_] = table[k2]
        R = tab[keys] - (Hm @ sd0["blocks.0.mlp.W_out"] + sd0["blocks.0.mlp.b_out"]); dW = Hp @ R
        sd = dict(sd0); sd["blocks.0.mlp.W_out"] = sd0["blocks.0.mlp.W_out"] + dW
        r = score(forward(sd0, toks, dict(P=P1, table=tab))[0], forward(sd, toks)[0])
        r["edit"] = f"row {kname(k_)} := row {kname(k2)}"; res["T"].append(r)
print("T done", len(res["T"]), round(time.perf_counter() - t0), flush=True)
# ---- A: attention of L0H0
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
for nm, fn in [(f"look {n} back", (lambda n: lambda i: max(i - n, 0))(n)) for n in (0, 2, 3, 4, 5)] + [("look at BOS", lambda i: 0)]:
    P = pattern(fn); sd = compile_attention(P)
    net, r_ = forward(sd, toks); r = score(forward(sd0, toks, dict(P=P, table=table))[0], net)
    r["edit"] = f"L0H0 {nm}"; r["head_mass_on_target"] = round((r_["A00"] * P).sum(-1)[:, 1:].mean().item(), 3)
    res["A"].append(r); print(r, flush=True)
# ---- Z: switch off heads (zero output) on both sides
for l in range(L):
    for h in range(H):
        if (l, h) == (0, 0): continue
        sd = dict(sd0); W = sd0[f"blocks.{l}.attn.W_O"].clone(); W[h] = 0; sd[f"blocks.{l}.attn.W_O"] = W
        r = score(forward(sd, toks, dict(P=P1, table=table))[0], forward(sd, toks)[0]); r["edit"] = f"L{l}H{h} off"
        res["Z"].append(r); print(r, flush=True)

def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0; hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [round(float(lo), 3), round(float(hi), 3)]
summary = {}
for fam, rows in res.items():
    eff = [r for r in rows if r["n_changed"] > 0]; npass = sum(r["agree_changed"] >= 0.9 for r in eff)
    nc = sum(r["n_changed"] for r in eff); na = sum(r["n_agree_changed"] for r in eff)
    summary[fam] = dict(edits=len(rows), no_effect=len(rows) - len(eff), with_effect=len(eff), pass_=npass, pass_rate_CP95=cp(npass, len(eff)) if eff else None,
                        pooled_agree_changed=round(na / nc, 4) if nc else None,
                        mean_agree_seq=round(sum(r["agree_seq"] for r in eff) / len(eff), 4) if eff else None,
                        worst=sorted(eff, key=lambda r: r["agree_changed"])[:5])
    print(fam, {k: v for k, v in summary[fam].items() if k != "worst"}, flush=True)
    for w in summary[fam]["worst"]: print("   worst:", w["edit"], w["agree_changed"], "effect", w["effect"], flush=True)
out = ROOT / "runs/M6/19n"; out.mkdir(parents=True, exist_ok=True)
json.dump(dict(summary=summary, edits=res, seconds=round(time.perf_counter() - t0)), open(out / "suite.json", "w"), indent=1)
print("seconds", round(time.perf_counter() - t0))
