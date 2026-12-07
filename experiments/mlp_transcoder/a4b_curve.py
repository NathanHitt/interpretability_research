"""Stage A4b: is MLP-0 a low-dimensional curve? Replace it by f(x) = mlp(mu + P_r (x - mu)), P_r = projector on the
top-r clean input directions (r = 1: a 1-D piecewise-linear curve of one scalar read from the input). Diagnostic on
the network with only MLP-0 replaced: all single tests + all swap/delete/gdelete pairs, with failure classes.
usage: python experiments/mlp_transcoder/a4b_curve.py <model> [--ranks 1 2 3]"""
import argparse, importlib.util, json, sys
from pathlib import Path
import torch
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--ranks", type=int, nargs="*", default=[1, 2, 3, 4, 6, 8])
ap.add_argument("--layer", type=int, default=0); A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[2]
sys.argv = ["m7", A.model, "--n", "1000"]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py"); m7 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m7)
except ImportError:
    pass
sd, M = m7.sd, m7.M; l = A.layer; p = f"blocks.{l}."
mlp = lambda x: M.act(x @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]
_, RC = m7.run(m7.ALL, m7.NET); xc = RC[("xin", l)].reshape(-1, RC[("xin", l)].shape[-1]); mu = xc.mean(0)
_, S, Vh = torch.linalg.svd(xc - mu, full_matrices=False)
Xm, Dm = m7.X[:500], m7.DON[:500]; _, NDON = m7.run(Dm, m7.NET); PAIRS = m7.multi_sets(0, 1)[2]
out = {}
print("input variance shares", [round(v, 4) for v in (S ** 2 / (S ** 2).sum()).tolist()][:10], flush=True)
for r in [r_ for r_ in A.ranks if r_ <= len(S)]:
    P = Vh[:r].T @ Vh[:r]
    f = lambda x, P=P: mlp(mu + (x - mu) @ P)
    rw = dict(att={}, mlp={l: f}, head={})
    res = m7.evaluate(rw); fails = m7.fails_of(res)
    # number of linear pieces of the curve along the clean range (r = 1)
    info = {}
    if r == 1:
        t = (xc - mu) @ Vh[0]; grid = torch.linspace(t.min(), t.max(), 20001)[:, None] * Vh[0] + mu
        on = (grid @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) > 0
        info["pieces_on_clean_range"] = int((on[1:] != on[:-1]).any(1).sum()) + 1
        info["distinct_clean_t"] = int(t.round(decimals=2).unique().numel())
    mns, marg = m7.means_for(rw); _, don = m7.run(Dm, rw); x = 0; ns = npr = 0; worst = []
    for st in PAIRS:
        a_ = m7.run(Xm, rw, ("multi", st), don, mns, marg)[0]; n_, mg = m7.net_ans_margin(Xm, st, NDON)
        ag = (a_ == n_).float().mean().item()
        if ag >= m7.TOL:
            x += 1
        else:
            c = m7.fail_class(m7.classify(a_, n_, mg)); ns += c == "structural"; npr += c == "precision"
            worst.append((round(ag, 3), " + ".join(map(m7.tname, st)), c))
    out[r] = dict(clean=m7.clean_agree(rw)[0], singles_pass=len(res) - len(fails), singles_fail=fails, pairs_pass=x, pairs_n=len(PAIRS),
                  pairs_cp99=round(m7.cp_lower(x, len(PAIRS)), 4), pair_fail_structural=int(ns), pair_fail_precision=int(npr),
                  worst=sorted(worst)[:6], **info)
    print("rank", r, json.dumps(out[r]), flush=True)
    if not fails and out[r]["pairs_cp99"] >= 0.95:
        break
json.dump(out, open(Path(__file__).resolve().parent / f"A4b_curve_{A.model}_mlp{l}.json", "w"), indent=1)
