"""E015f: LayerNorm scale as a small linear regression on interpretable features of (count j, position), for L0.ln_2
and L1.ln_1 of bce_aaaastar; other LayerNorms constant. (a) OLS on log variance, sequential; (b) coefficients fitted to
the network's outputs. Exhaustive agreement vs number of coefficients."""
import json, sys
from pathlib import Path
import torch
import torch.nn.functional as Fn
ROOT = Path(__file__).resolve().parents[1]
src = open(ROOT / "scripts" / "e015_ln_table.py").read()
src = src[: src.index("res = dict(model=name")]
sys.argv = sys.argv[:1]
exec(compile(src, "e015_ln_table.py", "exec"))
ORDER = ["L0.ln_1", "L0.ln_2", "L1.ln_1", "L1.ln_2", "ln_f"]
REG = ["L0.ln_2", "L1.ln_1"]
GROUPS = [
    ("start flag", lambda j, p: [(j == 0).float()]),
    ("j mod 4", lambda j, p: [((j % 4 == r) & (j > 0)).float() for r in (1, 2, 3)]),
    ("pos poly", lambda j, p: [p / 150, (p / 150) ** 2, (p / 150) ** 3]),
    ("j poly", lambda j, p: [j / 50, (j / 50) ** 2]),
    ("pos x j mod 4", lambda j, p: [p / 150 * ((j % 4 == r) & (j > 0)).float() for r in (1, 2, 3)]),
    ("pos x j", lambda j, p: [p / 150 * j / 50]),
]


def features(b, ng):
    j, p = b["j"].float(), b["pos"].float()
    cols = [torch.ones_like(j)]
    for _, f in GROUPS[:ng]:
        cols += f(j, p)
    return torch.stack(cols, -1)


state = {}


def install(params):
    """params: {ln: ('const', c) | ('reg', beta, ng)}; patch LayerNorm forwards (scale from params, batch in state)."""
    saved = {}
    for k, pr in params.items():
        m = lns[k]; saved[k] = m.forward
        if pr[0] == "const":
            m.forward = (lambda x, m=m, c=pr[1]: (x - x.mean(-1, keepdim=True)) / (c + m.eps) ** 0.5 * m.weight + m.bias)
        else:
            def fwd(x, m=m, k=k):
                beta, ng = state["beta"][k], params[k][2]
                lv = features(batches[state["i"]], ng) @ beta
                return (x - x.mean(-1, keepdim=True)) / (lv.exp() + m.eps).sqrt().unsqueeze(-1) * m.weight + m.bias
            m.forward = fwd
    return saved


def uninstall(saved):
    for k, f in saved.items():
        lns[k].forward = f


def agreement(params):
    saved = install(params); ok = tot = 0
    with torch.no_grad():
        for i, (b, lb) in enumerate(zip(batches, base)):
            state["i"] = i
            lo = model(input_ids=b["ids"], position_ids=b["pos"]).logits
            mask = (b["ids"] == tok.pad_token_id) | (b["ids"] == tok.eos_token_id)
            ag = (((lo > 0) == (lb > 0)).all(-1) | mask).all(-1); ok += ag.sum().item(); tot += len(ag)
    uninstall(saved)
    return ok / tot


def record_var(k, params):
    """variance at LayerNorm k's input under the program `params` (k itself and later LNs untouched)."""
    rec = []
    saved = install(params)
    h = lns[k].register_forward_hook(lambda mod, inp, out: rec.append(inp[0].var(-1, unbiased=False)))
    with torch.no_grad():
        for i, b in enumerate(batches):
            state["i"] = i
            model(input_ids=b["ids"], position_ids=b["pos"])
    h.remove(); uninstall(saved)
    return rec


def ols_sequential(ng):
    params, state["beta"] = {}, {}
    for k in ORDER:
        v = record_var(k, params)
        if k in REG:
            X = torch.cat([features(b, ng)[:, :-1].reshape(-1, ng_cols(ng)) for b in batches])
            y = torch.cat([vv[:, :-1].flatten() for vv in v]).log()
            beta = torch.linalg.lstsq(X, y.unsqueeze(-1)).solution.squeeze(-1)
            state["beta"][k] = beta; params[k] = ("reg", beta, ng)
        else:
            params[k] = ("const", torch.cat([vv[:, :-1].flatten() for vv in v]).mean().item())
    return params


def ng_cols(ng):
    return 1 + sum(len(f(torch.zeros(1), torch.zeros(1))) for _, f in GROUPS[:ng])


def behaviour_fit(params, ng, steps=150, lr=0.02):
    betas = {k: state["beta"][k].clone().requires_grad_(True) for k in REG}
    state["beta"] = betas
    opt = torch.optim.Adam(list(betas.values()), lr=lr)
    saved = install(params)
    torch.set_grad_enabled(True)
    for s in range(steps):
        opt.zero_grad(); tot = 0.0
        for i, (b, lb) in enumerate(zip(batches, base)):
            state["i"] = i
            lo = model(input_ids=b["ids"], position_ids=b["pos"]).logits
            keep = ~((b["ids"] == tok.pad_token_id) | (b["ids"] == tok.eos_token_id))
            loss = Fn.binary_cross_entropy_with_logits(lo[keep], torch.sigmoid(lb[keep] * 4))  # sharpened targets
            (loss / len(batches)).backward(); tot += loss.item()
        opt.step()
    torch.set_grad_enabled(False)
    uninstall(saved)
    state["beta"] = {k: v.detach() for k, v in betas.items()}
    return {k: (("reg", state["beta"][k], ng) if k in REG else v) for k, v in params.items()}


res = dict(features=[g for g, _ in GROUPS], ladder=[])
for p in model.parameters():
    p.requires_grad_(False)
for ng in range(1, len(GROUPS) + 1):
    params = ols_sequential(ng)
    a_ols = agreement(params)
    params_b = behaviour_fit(params, ng)
    a_beh = agreement(params_b)
    row = dict(groups=[g for g, _ in GROUPS[:ng]], coefficients_per_LN=ng_cols(ng), agreement_ols=round(a_ols, 4),
               agreement_behaviour_fit=round(a_beh, 4),
               coefficients_behaviour={k: [round(x, 3) for x in state["beta"][k].tolist()] for k in REG})
    res["ladder"].append(row)
    print(f"{ng_cols(ng):2d} coefs/LN  OLS {a_ols:.4f}  behaviour {a_beh:.4f}  {row['groups'][-1]}", flush=True)
json.dump(res, open(ROOT / "runs" / "E015" / "regression.json", "w"), indent=1)
