"""M6: edit-direction test on 19n (see experiment_log M6). usage: python scripts/m6_edit_19n.py -> runs/M6/19n/edits.json"""
import copy, json, math, sys, torch, importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb)
torch.set_grad_enabled(False)
c, sd0, cfg, toks = lb.i5.setup("19n"); M = lb.TLForward(sd0, cfg); T = toks.shape[1]; L, H = M.L, M.H
A_, B_, C_ = 2, 3, 4                                           # token ids of a, b, c

def forward(sd, tk, twin=None):
    """twin: None (network) or dict(shift=int, table=[100*100, d] tensor). returns answers [B, T-1], record"""
    x = sd["embed.W_E"][tk] + sd["pos_embed.W_pos"][:T]; Bn = tk.shape[0]; rec = {}
    for l in range(L):
        p = f"blocks.{l}."
        q = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_Q"]) + sd[p+"attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_K"]) + sd[p+"attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_V"]) + sd[p+"attn.b_V"]
        s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])
        s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        A = s.softmax(-1)
        if twin is not None and l == 0:
            P = torch.zeros(T, T)
            for i in range(T): P[i, max(i + twin["shift"], 0)] = 1
            A[:, 0] = P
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
d = rec["m0"].shape[-1]; dh = rec["hid"].shape[-1]
def means(x, key):
    tab = torch.zeros(100 * 100, x.shape[-1]).index_add_(0, key.reshape(-1), x.reshape(-1, x.shape[-1]))
    cnt = torch.bincount(key.reshape(-1), minlength=100 * 100).float()
    return tab / cnt.clamp(min=1)[:, None], cnt
table, cnt = means(rec["m0"], key); hbar, _ = means(rec["hid"], key)
keys = torch.nonzero(cnt > 0).flatten()
twin0 = dict(shift=-1, table=table)
base_twin, _ = forward(sd0, toks, twin0)
print("unedited: twin vs network", (base_twin == base_net).float().mean().item(), flush=True)

def edit_table(rows):
    """rows: {(tok, prev): (tok2, prev2)} -> program table edit + min-norm W_out edit mapping mean hidden to the new rows"""
    tab = table.clone()
    for (t, p_), (t2, p2) in rows.items(): tab[t * 100 + p_] = table[t2 * 100 + p2]
    Hm = hbar[keys]                                                    # [K, dh]
    R = tab[keys] - (Hm @ sd0["blocks.0.mlp.W_out"] + sd0["blocks.0.mlp.b_out"])   # required change of output, [K, d]
    dW = torch.linalg.pinv(Hm) @ R                                     # min-norm solution of Hm dW = R
    sd = dict(sd0); sd["blocks.0.mlp.W_out"] = sd0["blocks.0.mlp.W_out"] + dW
    return dict(shift=-1, table=tab), sd, dict(rel_dW=round((dW.norm() / sd0["blocks.0.mlp.W_out"].norm()).item(), 4),
                                               fit_resid=round((Hm @ dW - R).norm().item(), 6))

def edit_shift(n):
    """program: L0H0 points n back. weights: W_Q' with wpe[i] W_Q' = wpe[i-(n-1)] W_Q, wte W_Q' = wte W_Q (least squares)"""
    WQ = sd0["blocks.0.attn.W_Q"][0]; E = sd0["embed.W_E"]; Pp = sd0["pos_embed.W_pos"][:T]
    src = torch.tensor([max(i - (n - 1), 0) for i in range(T)])
    X = torch.cat([E, Pp]); Y = torch.cat([E @ WQ, Pp[src] @ WQ])
    WQn = torch.linalg.lstsq(X, Y).solution
    sd = dict(sd0); W = sd0["blocks.0.attn.W_Q"].clone(); W[0] = WQn; sd["blocks.0.attn.W_Q"] = W
    return dict(shift=-n, table=table), sd, dict(rel_dW=round(((WQn - WQ).norm() / WQ.norm()).item(), 4),
                                                 fit_resid=round((X @ WQn - Y).norm().item() / Y.norm().item(), 6))

def edit_shift_opt(n, steps=400):
    """weights: optimise ONLY L0H0's W_Q, W_K, b_Q, b_K so that its attention puts its mass n back (the program's
    pattern is the objective; network answers are not used)"""
    E = sd0["embed.W_E"]; Pp = sd0["pos_embed.W_pos"][:T]
    WQ = sd0["blocks.0.attn.W_Q"][0].clone().requires_grad_(True); WK = sd0["blocks.0.attn.W_K"][0].clone().requires_grad_(True)
    bQ = sd0["blocks.0.attn.b_Q"][0].clone().requires_grad_(True); bK = sd0["blocks.0.attn.b_K"][0].clone().requires_grad_(True)
    tgt = torch.tensor([max(i - n, 0) for i in range(T)]); mask = ~torch.tril(torch.ones(T, T, dtype=torch.bool))
    opt = torch.optim.Adam([WQ, WK, bQ, bK], lr=0.01); tk = toks[:4000]
    with torch.enable_grad():
        for _ in range(steps):
            x = E[tk] + Pp; s_ = ((x @ WQ + bQ) @ (x @ WK + bK).transpose(-1, -2)) / math.sqrt(cfg["d_head"])
            lp = s_.masked_fill(mask, float("-inf")).log_softmax(-1)
            loss = -lp[:, torch.arange(1, T), tgt[1:]].mean(); opt.zero_grad(); loss.backward(); opt.step()
    sd = dict(sd0)
    for nm, w in (("W_Q", WQ), ("W_K", WK), ("b_Q", bQ), ("b_K", bK)):
        W = sd0[f"blocks.0.attn.{nm}"].clone(); W[0] = w.detach(); sd[f"blocks.0.attn.{nm}"] = W
    return dict(shift=-n, table=table), sd, dict(rel_dW=round(((WQ.detach() - sd0["blocks.0.attn.W_Q"][0]).norm() / sd0["blocks.0.attn.W_Q"][0].norm()).item(), 4),
                                                 final_loss=round(loss.item(), 4))

edits = {"E1b L0H0 points 2 back (q/k optimised to the program's pattern)": edit_shift_opt(2),"E1 L0H0 points 2 back": edit_shift(2),
         "E2 b and c count as equal": edit_table({(C_, B_): (C_, C_), (B_, C_): (B_, B_)}),
         "E3 c is never a duplicate": edit_table({(C_, C_): (C_, A_)})}
res = {}
for name, (tw, sd, info) in edits.items():
    prog, _ = forward(sd0, toks, tw)                   # edited program (twin with the edit)
    net, r = forward(sd, toks)                         # edited network
    changed = prog != base_twin
    row = dict(info, effect=round(changed.float().mean().item(), 4),
               agree_pos=round((net == prog).float().mean().item(), 4), agree_seq=round((net == prog).all(1).float().mean().item(), 4),
               agree_on_changed=round((net == prog)[changed].float().mean().item(), 4) if changed.any() else None,
               net_unchanged_where_prog_changed=round((net == base_net)[changed].float().mean().item(), 4) if changed.any() else None)
    if "points" in name:
        tgt = torch.tensor([max(i - 2, 0) for i in range(T)])
        row["edited_net_L0H0_mass_on_i-2"] = round(r["A00"][:, torch.arange(2, T), tgt[2:]].mean().item(), 3)
    res[name] = row; print(name, row, flush=True)
out = ROOT / "runs/M6/19n"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / "edits.json", "w"), indent=1)
