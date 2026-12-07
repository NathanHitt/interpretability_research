"""M12: network fragility profile (experiment_log M12). Runs BEFORE any rewrite is tried; needs only the network.
For every single test and every pair (swap / delete / gdelete atoms on distinct components): the network's logit margin
at each answer position (top logit - runner-up). A regime is FRAGILE when many answers are near-ties, so ANY rewrite
whose logit error exceeds the margin flips them. Reports per test: share of rows with margin < eps (absolute, and
relative to the clean median margin), the network's own agreement with its clean answer, and the precision budget
= the margin quantile q such that a replacement passing TOL must keep its logit error below it on (almost) every row.
Also attributes fragility to components: how often a component's ablation appears among the fragile pairs.
usage: python scripts/m12_fragility.py <model> [--n 300]"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import torch

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--n", type=int, default=300)
ap.add_argument("--rel", type=float, default=0.1); ap.add_argument("--frag_share", type=float, default=0.05)
A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["m7", A.model, "--n", str(A.n)]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py"); m7 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m7)
except ImportError:
    pass
t0 = time.perf_counter(); sd = m7.sd; WU, bU = sd["unembed.W_U"], sd["unembed.b_U"]
X = m7.X[:A.n]; _, ndon = m7.run(m7.DON[:A.n], m7.NET)
clean_ans, _ = m7.run(X, m7.NET)


def margins(iv):
    a, r = m7.run(X, m7.NET, iv, ndon, m7.net_means, m7.net_marg)
    L = m7.L - 1
    x = r[("xin", L)] + r["comps"][("mlp", L)]
    lg = (x @ WU + bU)[:, 1:]
    top2 = lg.topk(2, -1).values
    return (top2[..., 0] - top2[..., 1]), a


m_clean, _ = margins(None); med = m_clean.median().item()
eps_abs = A.rel * med
# TOL = share of positions that must agree; a replacement passes only if its logit error stays below the margin on
# >= TOL of rows -> the budget is the (1 - TOL) margin quantile (rows below it may be lost, the rest must hold)
q_tol = 1 - m7.TOL


def profile(iv):
    mg, a = margins(iv)
    f = mg.flatten()
    return dict(near_tie=round((f < eps_abs).float().mean().item(), 4), lt1=round((f < 1).float().mean().item(), 4),
                budget=round(torch.quantile(f, q_tol).item(), 3), median=round(f.median().item(), 2),
                net_vs_clean=round((a == clean_ans).float().mean().item(), 3))


singles = [iv for iv in m7.TESTS if iv[0] != "clean"]
rep = dict(model=A.model, clean_median_margin=round(med, 2), eps_abs=round(eps_abs, 3), tol=m7.TOL,
           clean_budget=round(torch.quantile(m_clean.flatten(), q_tol).item(), 3), singles={}, pairs={})
for iv in singles:
    rep["singles"][m7.tname(iv)] = profile(iv)
pairs = m7.multi_sets(0, 1)[2]
for st in pairs:
    rep["pairs"][" + ".join(m7.tname(a_) for a_ in st)] = profile(("multi", st))
frag = lambda p_: p_["near_tie"] >= A.frag_share
fs = [k for k, v in rep["singles"].items() if frag(v)]
fp = [k for k, v in rep["pairs"].items() if frag(v)]
# attribution: components whose ablation appears in fragile pairs far more than chance
cnt = {}
for k in fp:
    for atom in k.split(" + "):
        c = " ".join(atom.split()[1:]); cnt[c] = cnt.get(c, 0) + 1
per_comp = {}
for k in rep["pairs"]:
    for atom in k.split(" + "):
        c = " ".join(atom.split()[1:]); per_comp[c] = per_comp.get(c, 0) + 1
rep["fragile_singles"] = fs
rep["fragile_pair_share"] = round(len(fp) / len(pairs), 4)
rep["fragility_by_component"] = sorted([(c, round(cnt[c] / per_comp[c], 3)) for c in cnt], key=lambda z: -z[1])
rep["seconds"] = round(time.perf_counter() - t0)
print(json.dumps({k: rep[k] for k in ("model", "clean_median_margin", "eps_abs", "clean_budget", "fragile_singles",
                                      "fragile_pair_share", "fragility_by_component")}, indent=1))
for k in fs:
    print("  ", k, rep["singles"][k])
out = ROOT / "runs/M12"; out.mkdir(parents=True, exist_ok=True)
json.dump(rep, open(out / f"fragility_{A.model}.json", "w"), indent=1)
print("seconds", rep["seconds"])
