"""E015c: LayerNorm log-variance = F(pos) + G(j) + u(pos) w(j) (+ BOS constant); weighted ALS on cell means.
Same tests as E015b on bce_aaaastar (exhaustive)."""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
src = open(ROOT / "scripts" / "e015b_curves.py").read()
src = src[: src.index("res = {}")]
sys.argv = sys.argv[:1]
exec(compile(src, "e015b_curves.py", "exec"))


def fit_interaction(var_list, iters=40):
    P = torch.cat([b["pos"][:, :-1].flatten() for b in batches]); J = torch.cat([b["j"][:, :-1].flatten() for b in batches])
    y = torch.cat([v[:, :-1].flatten() for v in var_list]).log()
    isb = J == 0
    bos_c = y[isb].mean()
    P, J, yy = P[~isb], J[~isb], y[~isb]
    C = torch.zeros(NP, NJ); S = torch.zeros(NP, NJ)
    C.index_put_((P, J), torch.ones_like(yy), accumulate=True); S.index_put_((P, J), yy, accumulate=True)
    obs = C > 0; M = torch.where(obs, S / C.clamp_min(1), torch.zeros(()))
    F = torch.zeros(NP); G = torch.zeros(NJ); u = torch.zeros(NP); w = torch.zeros(NJ)
    a = (S.sum() / C.sum())
    for it in range(iters):
        R = M - a - u.view(-1, 1) * w.view(1, -1)
        for _ in range(5):  # additive part by weighted backfitting
            F = ((C * (R - G.view(1, -1))).sum(1) / C.sum(1).clamp_min(1e-9)); F = torch.where(C.sum(1) > 0, F, torch.zeros(()))
            G = ((C * (R - F.view(-1, 1))).sum(0) / C.sum(0).clamp_min(1e-9)); G = torch.where(C.sum(0) > 0, G, torch.zeros(()))
        R2 = M - a - F.view(-1, 1) - G.view(1, -1)
        if it == 0:
            w = torch.ones(NJ)
        u = (C * R2 * w.view(1, -1)).sum(1) / (C * w.view(1, -1) ** 2).sum(1).clamp_min(1e-9)
        w = (C * R2 * u.view(-1, 1)).sum(0) / (C * u.view(-1, 1) ** 2).sum(0).clamp_min(1e-9)
    pred_cells = a + F.view(-1, 1) + G.view(1, -1) + u.view(-1, 1) * w.view(1, -1)
    pred = pred_cells[P, J]
    r2 = 1 - ((yy - pred) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
    return dict(a=a, F=F, G=G, u=u, w=w, bos=bos_c), r2.item()


def scales_int(p, idx, eps):
    b = batches[idx]
    lv = p["a"] + p["F"][b["pos"]] + p["G"][b["j"]] + p["u"][b["pos"]] * p["w"][b["j"]]
    lv = torch.where(b["j"] == 0, p["bos"], lv)
    return (1 / (lv.exp() + eps).sqrt()).unsqueeze(-1)


def evaluate_int(cfg, sequential):
    saved, W, cur, r2s = {}, {}, {}, {}
    for k in ORDER:
        if cfg[k] == "exact":
            continue
        if sequential:
            rec = []
            hk = lns[k].register_forward_hook(lambda mod, inp, out: rec.append(inp[0].var(-1, unbiased=False)))
            for i, b in enumerate(batches):
                for kk in W:
                    cur[kk] = W[kk](i)
                model(input_ids=b["ids"], position_ids=b["pos"])
            hk.remove()
        else:
            rec = [1 / s ** 2 - lns[k].eps for s in S[k]]
        p, r2 = fit_interaction(rec)
        r2s[k] = round(r2, 4)
        W[k] = (lambda i, p=p, k=k: scales_int(p, i, lns[k].eps))
        m = lns[k]; saved[k] = m.forward
        m.forward = (lambda x, m=m, k=k: (x - x.mean(-1, keepdim=True)) * cur[k] * m.weight + m.bias)
    ok = tot = 0
    for i, (b, lb) in enumerate(zip(batches, base)):
        for kk in W:
            cur[kk] = W[kk](i)
        lo = model(input_ids=b["ids"], position_ids=b["pos"]).logits
        mask = (b["ids"] == tok.pad_token_id) | (b["ids"] == tok.eos_token_id)
        ag = (((lo > 0) == (lb > 0)).all(-1) | mask).all(-1); ok += ag.sum().item(); tot += len(ag)
    for k in saved: lns[k].forward = saved[k]
    return round(ok / tot, 4), r2s


res = {}
E, CU = "exact", "curves"
res["problem LN only (others exact)"] = evaluate_int({**{k: E for k in ORDER}, "L1.ln_1": CU}, False)
for seq in (False, True):
    tag = "sequential" if seq else "network fit"
    res[f"{tag}: ALL LNs (self-contained)"] = evaluate_int({k: CU for k in ORDER}, seq)
for k, v in res.items():
    print(v[0], k, v[1], flush=True)
json.dump(res, open(ROOT / "runs" / "E015" / "interaction.json", "w"), indent=1)
