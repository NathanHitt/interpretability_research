"""M7-14: MLP0 of 14 as count table (rounded / interpolated) + first-order Taylor offset; full M7 suite."""
import importlib.util, json, sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0], "14"]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py")
m7 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m7)
except ImportError:
    pass
torch.set_grad_enabled(False)
NET = m7.NET; ALL = m7.ALL; sd = m7.sd; T = m7.T
KEY = ("pos", "cnt0_2")
base = m7.build_table(NET, 0, KEY)
_, r = m7.run(ALL, NET)
comps = r["comps"]
xm = comps["wte"] + comps["wpe"] + sum(comps[("head", 0, h)] for h in range(m7.H)) + sd["blocks.0.attn.b_O"]
key = m7.encode([r["var"][n] for n in KEY]); kk = key.reshape(-1)
i = torch.searchsorted(base["keys"], kk); K = len(base["keys"]); d = xm.shape[-1]
def kmean(z):
    return torch.zeros(K, z.shape[-1]).index_add_(0, i, z.reshape(-1, z.shape[-1])) / torch.bincount(i, minlength=K).float()[:, None]
xbar = kmean(xm); hbar = kmean(comps[("head", 0, 0)])
p = "blocks.0."
def mlp(x):
    return m7.M.act(x @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]
with torch.enable_grad():
    J = torch.stack([torch.autograd.functional.jacobian(mlp, xbar[k_]).T for k_ in range(K)])   # [K, d_in, d_out]
print("check: J @ dx vs true dm on clean inputs (relative error of the first-order term)", flush=True)
mtrue = comps[("mlp", 0)].reshape(-1, d); lin = base["rows"][i] + torch.einsum("nd,nde->ne", xm.reshape(-1, d) - xbar[i], J[i])
print("  table only resid", round(((mtrue - base["rows"][i]).norm() / mtrue.norm()).item(), 5),
      "| table + Taylor resid", round(((mtrue - lin).norm() / mtrue.norm()).item(), 5), flush=True)
T_all = (xbar.reshape(K, d), J, "all"); T_h0 = (hbar, J, ("head", 0, 0))
cnt_of_key = (base["keys"] % 100); pos_of_key = base["keys"] // 100
Jc = torch.stack([J[cnt_of_key == c_].mean(0) for c_ in range(T)]) if True else None
J_per_count = Jc[cnt_of_key]                                     # [K, d, d]: one slope per count
J_shared = J.mean(0, keepdim=True).expand_as(J)                   # one slope for everything
nonbos = pos_of_key != 0
J_shared_nb = J.clone(); J_shared_nb[nonbos] = J[nonbos].mean(0)  # one slope for non-BOS positions, BOS rows kept
variants = {"V6 table + Taylor, ONE slope per count": dict(base, taylor=(xbar, J_per_count, "all")),
            "V7 table + Taylor, ONE shared slope": dict(base, taylor=(xbar, J_shared, "all")),
            "V8 table + Taylor, one slope for non-BOS (BOS rows own)": dict(base, taylor=(xbar, J_shared_nb, "all"))}
_old = {"V1 table, rounded count": dict(base),
            "V2 table, continuous count": dict(base, interp="cnt0_2"),
            "V3 table + Taylor (MLP0 input)": dict(base, taylor=T_all),
            "V4 table + Taylor (L0H0 output only)": dict(base, taylor=T_h0),
            "V5 continuous count + Taylor (MLP0 input)": dict(base, interp="cnt0_2", taylor=T_all)}
WATCH = ["qk q 0 0 wpe", "qk k 0 0 wte", "value 0 0 2"]
out = {}
for nm, tab in variants.items():
    rw = dict(att={}, mlp={0: tab}); ca = m7.clean_agree(rw); res = m7.evaluate(rw)
    fails = {k: [round(v[0], 3), round(v[1], 3)] for k, v in res.items() if v[0] < m7.TOL}
    out[nm] = dict(clean=[round(ca[0], 5), round(ca[1], 5)], passing=f"{len(res) - len(fails)}/{len(res)}", failing=fails,
                   watch={w: [round(res[w][0], 3), round(res[w][1], 3)] for w in WATCH})
    print(nm, "| clean", out[nm]["clean"], "| passing", out[nm]["passing"], "| watch", out[nm]["watch"], "| other fails",
          {k: v for k, v in fails.items() if k not in WATCH}, flush=True)
(ROOT / "runs/M7/14").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "runs/M7/14/mlp0_variants_slopes.json", "w"), indent=1)
