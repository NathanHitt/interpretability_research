"""Stage A4d: are the top-r clean input directions of an MLP program variables? (experiment_log 'MLP-T A4d plan')
1. naming: variance of z = (x - mu) V_r explained by cell means of discrete program variables.
2. forms in the network with only this MLP replaced (all singles + all swap / delete / gdelete pairs):
   snap          f = mlp(mu + c(z) V_r), c = nearest cell centre           (table, key read from the input)
   snap+slope    f = affine piece of the MLP at the cell centre, applied to mu + P_r (x - mu)
   kmeans        same two forms with unlabelled k-means centres (same number of cells)
usage: python experiments/mlp_transcoder/a4d_named_directions.py <model> --layer 0 --rank 4 --keys tok,ptr0 tok,ptr0,pos"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import torch
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--layer", type=int, default=0); ap.add_argument("--rank", type=int, default=4)
ap.add_argument("--keys", nargs="*", default=["tok,ptr0"]); ap.add_argument("--kmeans", type=int, default=1); A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[2]
sys.argv = ["m7", A.model, "--n", "1000"]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py"); m7 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m7)
except ImportError:
    pass
t0 = time.perf_counter(); sd, M = m7.sd, m7.M; l = A.layer; r = A.rank; p = f"blocks.{l}."
W_in, b_in, W_out, b_out = sd[p + "mlp.W_in"], sd[p + "mlp.b_in"], sd[p + "mlp.W_out"], sd[p + "mlp.b_out"]
mlp = lambda x: M.act(x @ W_in + b_in) @ W_out + b_out
_, RC = m7.run(m7.ALL, m7.NET); d = RC[("xin", l)].shape[-1]; xc = RC[("xin", l)].reshape(-1, d); mu = xc.mean(0)
_, S, Vh = torch.linalg.svd(xc - mu, full_matrices=False); V = Vh[:r]; z = (xc - mu) @ V.T
var = {k: v.reshape(-1) for k, v in RC["var"].items() if torch.is_tensor(v) and v.dim() == 2 and not v.dtype.is_floating_point}
out = dict(model=A.model, layer=l, rank=r, variables=sorted(var), naming={}, forms={})
print("variables", sorted(var), "| z variance shares", [round(v, 3) for v in (z.var(0) / z.var(0).sum()).tolist()], flush=True)


def cells(keys):
    k = m7.encode([var[n_] for n_ in keys]); u, inv = k.unique(return_inverse=True)
    cen = torch.zeros(len(u), r).index_add_(0, inv, z) / torch.bincount(inv).float()[:, None]
    return cen, inv


def r2(keys):
    cen, inv = cells(keys); res = (z - cen[inv]).pow(2).sum(0); tot = (z - z.mean(0)).pow(2).sum(0)
    return [round(v, 3) for v in (1 - res / tot).tolist()], round((1 - res.sum() / tot.sum()).item(), 4), len(cen)


singles = [[n_] for n_ in sorted(var)]
cands = singles + [k.split(",") for k in A.keys if all(n_ in var for n_ in k.split(","))]
for ks in cands:
    per, tot, n = r2(ks); out["naming"][",".join(ks)] = dict(per_direction=per, all=tot, cells=n)
    print("naming", ",".join(ks).ljust(18), "cells", str(n).rjust(5), "| R2 per direction", per, "| all", tot, flush=True)

Xm, Dm = m7.X[:500], m7.DON[:500]; _, NDON = m7.run(Dm, m7.NET); PAIRS = m7.multi_sets(0, 1)[2]
NETP = [m7.net_ans_margin(Xm, st, NDON) for st in PAIRS]


def nearest(zz, cen):
    return torch.cat([torch.cdist(c_, cen).argmin(1) for c_ in zz.split(20000)])


def test(name, f, info):
    rw = dict(att={}, mlp={l: f}, head={}); res = m7.evaluate(rw); fails = m7.fails_of(res)
    mns, marg = m7.means_for(rw); _, don = m7.run(Dm, rw); x = ns = npr = 0; worst = []
    for st, (n_, mg) in zip(PAIRS, NETP):
        a_ = m7.run(Xm, rw, ("multi", st), don, mns, marg)[0]; ag = (a_ == n_).float().mean().item()
        if ag >= m7.TOL:
            x += 1
        else:
            c = m7.fail_class(m7.classify(a_, n_, mg)); ns += c == "structural"; npr += c == "precision"
            worst.append((round(ag, 3), " + ".join(map(m7.tname, st)), c))
    out["forms"][name] = dict(info, clean=round(m7.clean_agree(rw)[0], 4), singles_pass=len(res) - len(fails), singles_n=len(res),
                              singles_fail={k: v[:3] for k, v in fails.items()}, pairs_pass=x, pairs_n=len(PAIRS), pairs_cp99=round(m7.cp_lower(x, len(PAIRS)), 4),
                              pair_fail_structural=int(ns), pair_fail_precision=int(npr), worst=sorted(worst)[:6])
    o = out["forms"][name]
    print("FORM", name, "|", json.dumps({k: v for k, v in o.items() if k not in ("singles_fail", "worst")}), "| single fails", json.dumps(o["singles_fail"])[:400],
          "| worst pairs", o["worst"][:3], "|", round(time.perf_counter() - t0), "s", flush=True)
    json.dump(out, open(Path(__file__).resolve().parent / f"A4d_named_{A.model}_mlp{l}.json", "w"), indent=1)


def forms(tag, cen, own=None):
    on = ((mu + cen @ V) @ W_in + b_in > 0).float(); yc = mlp(mu + cen @ V)
    idx_c = nearest(z, cen); info = dict(cells=len(cen), distinct_affine_pieces=int(on.unique(dim=0).shape[0]),
                                         z_error_snap=round(((z - cen[idx_c]).pow(2).sum() / (z - z.mean(0)).pow(2).sum()).item(), 4))
    if own is not None:
        info["own_cell_is_nearest"] = round((idx_c == own).float().mean().item(), 4)

    def snap(x):
        zz = ((x - mu) @ V.T).reshape(-1, r); return yc[nearest(zz, cen)].reshape(*x.shape[:-1], -1)

    def slope(x):
        zz = ((x - mu) @ V.T).reshape(-1, r); i = nearest(zz, cen)
        return ((((mu + zz @ V) @ W_in + b_in) * on[i]) @ W_out + b_out).reshape(*x.shape[:-1], -1)

    test(f"snap[{tag}]", snap, info); test(f"snap+slope[{tag}]", slope, info)


ncell = None
for k in A.keys:
    ks = k.split(",")
    if not all(n_ in var for n_ in ks):
        print("skip key", k, flush=True); continue
    cen, inv = cells(ks); ncell = ncell or len(cen); forms(k, cen, inv)
if A.kmeans and ncell:
    g = torch.Generator().manual_seed(0); zs = z[torch.randperm(len(z), generator=g)[:60000]]; cen = zs[torch.randperm(len(zs), generator=g)[:ncell]].clone()
    for _ in range(40):
        i = nearest(zs, cen); new = torch.zeros_like(cen).index_add_(0, i, zs) / torch.bincount(i, minlength=len(cen)).float().clamp(min=1)[:, None]
        cen = torch.where(torch.bincount(i, minlength=len(cen))[:, None] > 0, new, cen)
    forms(f"kmeans{ncell}", cen)
print("done", round(time.perf_counter() - t0), "s", flush=True)
