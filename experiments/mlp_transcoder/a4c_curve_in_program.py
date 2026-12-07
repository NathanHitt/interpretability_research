"""Stage A4c: the 1-D curve form of MLP-0 inside the minimal self-contained program (M14 structure_min).
MLP0(z) := g(t), t = (z - mu) . v  (v = top clean direction of the PROGRAM's MLP-0 input), g = the MLP restricted to
that line (piecewise linear). Also: what t means (fit against count / position variables).
usage: python experiments/mlp_transcoder/a4c_curve_in_program.py <model> [--structure ...]"""
import argparse, importlib.util, json, sys
from pathlib import Path
import torch
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--structure", default=""); A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[2]
st_path = A.structure or str(ROOT / "runs/M14" / A.model / "structure_min.json")
sys.argv = ["m8", A.model, st_path, "--n", "1500"]
spec = importlib.util.spec_from_file_location("m8", ROOT / "scripts" / "m8_selfcontained.py"); m8 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m8)
except ImportError:
    pass
m7 = m8.m7; X, DON = m8.X, m8.DON
_, c = m8.prun(m8.ALL, {}); z = c["xin"][0]; zf = z.reshape(-1, z.shape[-1]); mu = zf.mean(0)
_, S, Vh = torch.linalg.svd(zf - mu, full_matrices=False); v = Vh[0]
t = ((zf - mu) @ v)
print("program MLP0 input variance shares", [round(x, 4) for x in (S ** 2 / (S ** 2).sum()).tolist()])
# meaning of t: regress on position, count of token a (cnt0_2), and the continuous share cntf0_2 / (T-1)
var = c["var"]; pos = var["pos"].reshape(-1).float(); cnt = var["cnt0_2"].reshape(-1).float(); cf = var["cntf0_2"].reshape(-1)
def r2(cols):
    Xr = torch.stack(cols + [torch.ones_like(t)], 1); w = torch.linalg.lstsq(Xr, t[:, None]).solution[:, 0]
    return round(1 - ((Xr @ w - t).pow(2).sum() / (t - t.mean()).pow(2).sum()).item(), 5), [round(x, 3) for x in w.tolist()]
print("t ~ count:", r2([cnt]), "| t ~ continuous count read (cntf):", r2([cf]), "| t ~ pos:", r2([pos]), "| t ~ cntf + pos:", r2([cf, pos]))
curve = lambda zz: m8.mlp_fn(0, mu + ((zz - mu) @ v)[..., None] * v)
tabs = {0: curve}
Xm, Dm = X[:500], DON[:500]; PAIRS = m7.multi_sets(0, 1)[2]; _, NDON = m7.run(Dm, m7.NET)
out = {}
for name, tb in (("exact MLP0", {}), ("MLP0 = curve g(t)", tabs)):
    pm, gmn, marg = m8.stats(tb); _, dctx = m8.prun(DON, tb)
    cl = (m8.prun(X, tb)[0] == m7.NET_ANS["clean"]).float().mean().item(); sf = {}
    for iv in m7.TESTS:
        if iv[0] == "clean":
            continue
        a_ = m8.prun(X, tb, iv, dctx, pm, gmn, marg)[0]; n_ = m7.NET_ANS[m7.tname(iv)]; ag = (a_ == n_).float().mean().item()
        if ag < m7.TOL:
            sf[m7.tname(iv)] = [round(ag, 3), m7.fail_class(m7.classify(a_, n_, m7.NET_MARGIN[m7.tname(iv)]))]
    _, dm = m8.prun(Dm, tb); x = 0; fl = []
    for st in PAIRS:
        a_ = m8.prun(Xm, tb, ("multi", st), dm, pm, gmn, marg)[0]; n_, mg = m7.net_ans_margin(Xm, st, NDON); ag = (a_ == n_).float().mean().item()
        if ag >= m7.TOL:
            x += 1
        else:
            fl.append((round(ag, 3), " + ".join(map(m7.tname, st)), m7.fail_class(m7.classify(a_, n_, mg))))
    out[name] = dict(clean=round(cl, 5), singles_pass=len(m7.TESTS) - 1 - len(sf), singles_fail=sf, pairs_pass=x, pairs_n=len(PAIRS),
                     pairs_cp99=round(m7.cp_lower(x, len(PAIRS)), 4), pair_fails=sorted(fl))
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open(Path(__file__).resolve().parent / f"A4c_curve_in_program_{A.model}.json", "w"), indent=1)
