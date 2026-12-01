"""P3c follow-up: what is in L9H1's OV table beyond 'exactly the next item'? Fits of richer templates (positive scales,
joint least squares): succ; succ+gt; graded 'later items decaying with distance' (one rate fitted); and the average
output strength by offset (y - x)."""
import json
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
torch.set_grad_enabled(False)
src = open(ROOT / "scripts" / "p3c_succ_effective.py").read()
src = src[: src.index("ov = {}")]
exec(compile(src, "p3c", "exec"))
l, h = 9, 1
out = {}
for c, t in ids.items():
    E = unit(eff(t)); n = len(t)
    A = unit(E @ model.W_V[l, h] @ model.W_O[l, h]) @ model.W_U[:, t]
    A = A - A.mean(-1, keepdim=True)
    i = torch.arange(n).view(n, 1); j = torch.arange(n).view(1, n)
    def fit(Ts):
        X = torch.stack([(T - T.mean(-1, keepdim=True)).flatten() for T in Ts], 1)
        w = torch.linalg.lstsq(X, A.flatten().unsqueeze(-1)).solution.squeeze(-1)
        return round(1 - ((A.flatten() - X @ w) ** 2).sum().item() / (A.flatten() ** 2).sum().item(), 3), [round(x, 2) for x in w.tolist()]
    best_dec = max(((fit([torch.where(j > i, torch.exp(-(j - i - 1).float() / tau), torch.zeros(()))])[0], tau)
                    for tau in (0.5, 1, 2, 3, 5, 8)), key=lambda x: x[0])
    off = {int(d): round(A[(j - i) == d].mean().item(), 2) for d in range(-3, 5) if ((j - i) == d).any()}
    out[c] = dict(succ=fit([(j == i + 1).float()])[0], succ_plus_gt=fit([(j == i + 1).float(), (j > i).float()]),
                  decaying_later=dict(r2=best_dec[0], tau=best_dec[1]), mean_logit_by_offset_out_minus_in=off)
    print(c, out[c], flush=True)
json.dump(out, open(ROOT / "notes" / "primitives" / "results" / "P3c_L9H1_residual.json", "w"), indent=1)
