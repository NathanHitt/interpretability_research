"""E015b: LayerNorm scale as two 1-D curves, v ~ f(abs position) + g(j) (+ BOS constant), or log v ~ F + G.
Fits to the network's variances or sequentially through the program; exhaustive agreement on bce_aaaastar."""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
src = open(ROOT / "scripts" / "e015_ln_table.py").read()
src = src[: src.index("res = dict(model=name")]
sys.argv = sys.argv[:1]
exec(compile(src, "e015_ln_table.py", "exec"))
ORDER = ["L0.ln_1", "L0.ln_2", "L1.ln_1", "L1.ln_2", "ln_f"]
NP = int(max(b["pos"].max() for b in batches)) + 1
NJ = int(max(b["j"].max() for b in batches)) + 1


def design(b):
    """one-hot design [B*T, NP + NJ + 1]: abs-position block, j block, BOS indicator (BOS rows use only the indicator)"""
    pos, j = b["pos"].flatten(), b["j"].flatten()
    isb = (j == 0)
    X = torch.zeros(len(pos), NP + NJ + 1)
    nb = ~isb
    X[nb.nonzero().flatten(), pos[nb]] = 1.
    X[nb.nonzero().flatten(), NP + j[nb]] = 1.
    X[isb, NP + NJ] = 1.
    return X


DES = [design(b) for b in batches]


def fit_curves(var_list, log):
    X = torch.cat([d.view(b["ids"].shape[0], -1, d.shape[-1])[:, :-1].reshape(-1, d.shape[-1]) for d, b in zip(DES, batches)])
    y = torch.cat([v[:, :-1].flatten() for v in var_list])
    y = y.log() if log else y
    w = torch.linalg.lstsq(X, y.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
    pred = X @ w
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return w, r2.item()


def scale_from(w, b, log, eps):
    v = DES[batches.index(b)] @ w if False else None  # placeholder (not used)
    return v


def scales(w, idx, log, eps):
    v = (DES[idx] @ w).view(batches[idx]["ids"].shape)
    v = v.exp() if log else v.clamp_min(1e-6)
    return (1 / (v + eps).sqrt()).unsqueeze(-1)


def evaluate(cfg, sequential, log):
    """cfg: {ln: 'curves' | 'constant' | 'exact'}"""
    saved, W, cur = {}, {}, {}
    for k in ORDER:
        if cfg[k] == "exact":
            continue
        if sequential or not W:
            pass
        rec = []
        hk = lns[k].register_forward_hook(lambda mod, inp, out: rec.append(inp[0].var(-1, unbiased=False)))
        if sequential:
            for i, b in enumerate(batches):
                for kk in W:
                    cur[kk] = W[kk](i)
                model(input_ids=b["ids"], position_ids=b["pos"])
        else:
            rec = [None]
        hk.remove()
        if not sequential:
            rec = [1 / s ** 2 - lns[k].eps for s in S[k]]  # network variances (recorded in the setup)
        if cfg[k] == "constant":
            c = torch.cat([v[:, :-1].flatten() for v in rec]).mean()
            W[k] = (lambda i, c=c, k=k: (1 / (c + lns[k].eps).sqrt()).expand(*batches[i]["ids"].shape, 1))
        else:
            w, r2 = fit_curves(rec, log)
            W[k] = (lambda i, w=w, k=k: scales(w, i, log, lns[k].eps))
            cfg.setdefault("_r2", {})[k] = round(r2, 4)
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
    return round(ok / tot, 4), cfg.get("_r2", {})


res = {}
E, CU, CO = "exact", "curves", "constant"
for log in (False, True):
    form = "log-additive" if log else "additive"
    res[f"{form}: problem LN only (others exact)"] = evaluate({**{k: E for k in ORDER}, "L1.ln_1": CU}, False, log)
    for seq in (False, True):
        tag = "sequential" if seq else "network fit"
        res[f"{form}, {tag}: ALL curves (self-contained)"] = evaluate({k: CU for k in ORDER}, seq, log)
        res[f"{form}, {tag}: curves on 4 failing, L1.ln_2 constant (self-contained)"] = evaluate({**{k: CU for k in ORDER}, "L1.ln_2": CO}, seq, log)
    for k, v in res.items():
        if k.startswith(form):
            print(v[0], k, v[1], flush=True)
json.dump(res, open(ROOT / "runs" / "E015" / "curves.json", "w"), indent=1)
