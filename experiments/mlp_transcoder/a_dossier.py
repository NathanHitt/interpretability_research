"""Stage A: dossier of one layer-0 MLP under every intervention type (PLAN.md A1-A5). No training.
Ground truth = the NETWORK. MLP-0's input changes only under layer-0 interventions (swap / delete / gdelete / value of
layer-0 heads, q / k source replacements of layer-0 heads), alone, in pairs and in random sets.
A1 input census   distance of the MLP input from clean inputs (NN ratio), share of variance outside the clean subspace
A2 function census on/off patterns of the hidden neurons (affine pieces): count, share of rows in pieces never used on
                   clean inputs, neurons that flip, how far the local affine map is from the clean ones
A3 downstream      answer flip rate when the MLP output is perturbed (per-row noise; fixed principal directions), per
                   regime -> error budget (perturbation size at which 1 - TOL of answers flip)
A4 simple forms    table[pos, count] plain / + slope per row: relative output error and answer agreement per regime
A5 neuron roles    per neuron: on-frequency, output share, variance explained by count / position / token / (pos, count)
usage: python experiments/mlp_transcoder/a_dossier.py <model> [--layer 0] [--n 300] [--key pos,cnt0_2]"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import torch

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--n", type=int, default=300); ap.add_argument("--key", default="pos,cnt0_2")
ap.add_argument("--n_pairs", type=int, default=300); ap.add_argument("--n_sets", type=int, default=200)
A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[2]
sys.argv = ["m7", A.model, "--n", str(A.n)]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py"); m7 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m7)
except ImportError:
    pass
t0 = time.perf_counter(); l = A.layer; sd, M, T, H, TOL = m7.sd, m7.M, m7.T, m7.H, m7.TOL
p = f"blocks.{l}."; W_in, b_in, W_out, b_out = sd[p + "mlp.W_in"], sd[p + "mlp.b_in"], sd[p + "mlp.W_out"], sd[p + "mlp.b_out"]
pre = lambda x: x @ W_in + b_in
mlp = lambda x: M.act(pre(x)) @ W_out + b_out
NH = W_in.shape[1]; BITS = (2 ** torch.arange(NH, dtype=torch.float64))
code = lambda x: ((pre(x) > 0).double() @ BITS)                       # one number per on/off pattern
X = m7.X; _, NDON = m7.run(m7.DON, m7.NET)
g = torch.Generator().manual_seed(0)
OUT = Path(__file__).resolve().parent; rep = dict(model=A.model, layer=l, d=W_in.shape[0], hidden=NH)

# ------------------------------------------------------------------------------------------------ clean reference
_, RC = m7.run(m7.ALL, m7.NET)
xc = RC[("xin", l)]; yc = mlp(xc); d = xc.shape[-1]
xc_f = xc.reshape(-1, d); ref = xc_f[torch.randperm(len(xc_f), generator=g)[:20000]]
clean_codes = code(xc_f).unique()
mu = xc_f.mean(0); U, S, Vh = torch.linalg.svd(xc_f - mu, full_matrices=False)
var_share = (S ** 2 / (S ** 2).sum()); rank99 = int((var_share.cumsum(0) < 0.99).sum()) + 1
Pc = Vh[:rank99].T @ Vh[:rank99]                                       # projector on the clean 99% subspace
dcc = (xc_f - mu).norm(dim=-1).pow(2).mean().sqrt().item()            # scale = rms spread of clean inputs (clean rows repeat, so NN spacing is 0)
pc1 = Vh[0]; t_clean = (xc_f - mu) @ pc1; T_LO, T_HI = t_clean.min().item(), t_clean.max().item()
sig_y = (yc - yc.mean((0, 1))).reshape(-1, d).norm(dim=-1).pow(2).mean().sqrt().item()   # rms size of the clean output variation
pr = lambda sv: round(((sv ** 2).sum() ** 2 / (sv ** 4).sum()).item(), 2)
rep["clean"] = dict(rows=len(xc_f), input_rank99=rank99, input_rank999=int((var_share.cumsum(0) < 0.999).sum()) + 1, input_participation_ratio=pr(S), input_var_share=[round(v, 4) for v in var_share.tolist()],
                    patterns=len(clean_codes), nn_dist_clean=round(dcc, 4), output_rms=round(sig_y, 4))
print("clean:", rep["clean"], flush=True)

# local affine maps: J(x) = W_in diag(on) W_out. Clean reference maps = one per clean pattern (deduplicated)
Jof = lambda on: torch.einsum("dn,bn,ne->bde", W_in, on.float(), W_out)
on_c = (pre(xc_f) > 0); cu, inv = code(xc_f).unique(return_inverse=True)
first = torch.zeros(len(cu), dtype=torch.long).scatter_(0, inv, torch.arange(len(inv)))
Jc = Jof(on_c[first]); occ = torch.bincount(inv).float()               # clean maps and how many rows use each


# ------------------------------------------------------------------------------------------------ intervention sets
def tgt(a):
    return a[1:] if a[0] in ("swap", "delete", "gdelete") else (("head", 0, a[2]) if a[0] == "value" else ("qk", a[2], a[3], a[1]))


# atoms that can change MLP-l's input: heads in layers <= l, MLPs in layers < l, value settings, q / k of heads <= l
atoms = [iv for iv in m7.TESTS if (iv[0] in ("swap", "delete", "gdelete") and ((iv[1] == "head" and iv[2] <= l) or (iv[1] == "mlp" and iv[2] < l)))
         or iv[0] == "value" or (iv[0] == "qk" and iv[2] <= l)]
pairs_all = [[a, b] for i, a in enumerate(atoms) for b in atoms[i + 1:] if tgt(a) != tgt(b)]
pairs = [pairs_all[j] for j in torch.randperm(len(pairs_all), generator=g)[:A.n_pairs].tolist()]
by_t = {}
for a in atoms:
    by_t.setdefault(tgt(a), []).append(a)
tl = list(by_t); sets3 = []
for _ in range(A.n_sets):
    k = int(torch.randint(3, min(len(tl), 8) + 1, (1,), generator=g))
    ts = [tl[j] for j in torch.randperm(len(tl), generator=g)[:k].tolist()]
    sets3.append([by_t[t_][int(torch.randint(len(by_t[t_]), (1,), generator=g))] for t_ in ts])
GROUPS = dict(single=[[a] for a in atoms], pair=pairs, set3plus=sets3)
name = lambda st: " + ".join(m7.tname(a) for a in st)
kind = lambda a: a[0] + ("" if a[0] != "qk" else f" {a[1]} {a[4] if isinstance(a[4], str) else 'comp'}")


def census(st):
    a_, r = m7.run(X, m7.NET, ("multi", st), NDON, m7.net_means, m7.net_marg)
    x = r[("xin", l)].reshape(-1, d)
    nn = torch.cdist(x[:3000], ref).min(1).values
    off = ((x - mu) - (x - mu) @ Pc).pow(2).sum() / (x - mu).pow(2).sum().clamp(min=1e-12)
    c = code(x); new = ~torch.isin(c, clean_codes)
    tt = (x - mu) @ pc1; outside = ((tt < T_LO) | (tt > T_HI)).float().mean().item()
    on = pre(x) > 0
    # distance of each row's affine map to the nearest clean map (relative Frobenius), on a subsample
    idx = torch.randperm(len(x), generator=g)[:400]; J = Jof(on[idx])
    dj = torch.cdist(J.reshape(len(idx), -1), Jc.reshape(len(Jc), -1)).min(1).values / Jc.reshape(len(Jc), -1).norm(dim=1).median()
    return dict(nn_ratio=round((nn.median() / dcc).item(), 4), nn_ratio_p90=round((torch.quantile(nn, 0.9) / dcc).item(), 4),
                outside_clean_range_pc1=round(outside, 4),
                off_subspace=round(off.item(), 4), patterns=int(c.unique().numel()), new_pattern_share=round(new.float().mean().item(), 4),
                map_dist_median=round(dj.median().item(), 3), net_vs_clean=round((a_ == m7.NET_ANS["clean"]).float().mean().item(), 3),
                on_rate=on.float().mean(0))


A1 = {}
for gname, sts in GROUPS.items():
    for st in sts:
        A1[(gname, name(st))] = (st, census(st))
    print("census", gname, len(sts), round(time.perf_counter() - t0), "s", flush=True)
on_clean = (pre(xc_f) > 0).float().mean(0)
regime = lambda c: "in-range" if c["nn_ratio_p90"] < 0.02 else ("near" if c["nn_ratio_p90"] < 0.2 else "off-range")   # NN distance / clean rms spread
rep["A1_A2_singles"] = {nm: dict({k: v for k, v in c.items() if k != "on_rate"}, regime=regime(c),
                                 flipped_neurons=[int(j) for j in ((c["on_rate"] - on_clean).abs() > 0.25).nonzero().flatten()])
                        for (gname, nm), (st, c) in A1.items() if gname == "single"}
summ = {}
for (gname, nm), (st, c) in A1.items():
    key = (gname, regime(c)); s = summ.setdefault(key, dict(n=0, nn=[], new=[], mapd=[], kinds={}))
    s["n"] += 1; s["nn"].append(c["nn_ratio"]); s["new"].append(c["new_pattern_share"]); s["mapd"].append(c["map_dist_median"])
    for a in st:
        s["kinds"][kind(a)] = s["kinds"].get(kind(a), 0) + 1
med = lambda v: round(sorted(v)[len(v) // 2], 3)
rep["A1_A2_summary"] = {f"{g_} / {r_}": dict(n=s["n"], nn_ratio_median=med(s["nn"]), new_pattern_share_median=med(s["new"]),
                                             map_dist_median=med(s["mapd"]), atom_kinds=s["kinds"]) for (g_, r_), s in sorted(summ.items())}
# which atom kinds push the input off-range (share of sets containing the kind that are off-range)
kcount, koff = {}, {}
for (gname, nm), (st, c) in A1.items():
    for kd in {kind(a) + " " + ("".join(map(str, a[1:])) if a[0] in ("swap", "delete", "gdelete") else (f"L0H{a[2]}" if a[0] == "value" else f"L{a[2]}H{a[3]}")) for a in st}:
        kcount[kd] = kcount.get(kd, 0) + 1; koff[kd] = koff.get(kd, 0) + (regime(c) == "off-range")
rep["A1_offrange_by_atom"] = dict(sorted(((k, round(koff[k] / kcount[k], 3)) for k in kcount), key=lambda z: -z[1]))
print(json.dumps(rep["A1_A2_summary"], indent=1), flush=True)
print("off-range share by atom", rep["A1_offrange_by_atom"], flush=True)
for nm_, c in rep["A1_A2_singles"].items():
    print("  single", nm_, {k: c[k] for k in ("regime", "nn_ratio", "nn_ratio_p90", "off_subspace", "outside_clean_range_pc1", "patterns", "new_pattern_share", "map_dist_median", "net_vs_clean")}, flush=True)

# ------------------------------------------------------------------------------------------------ A3 downstream budgets
Uo, So, Vo = torch.linalg.svd((yc - yc.mean((0, 1))).reshape(-1, d), full_matrices=False)
dirs = Vo[:8]                                                          # top principal output directions (rows)
EPS = [0.01, 0.03, 0.1, 0.3, 1.0]
probe_sets = {"clean": []}
far = sorted(rep["A1_A2_singles"].items(), key=lambda z: -z[1]["nn_ratio_p90"])[:10]
frag = [k for k, v in m7.FRAG.items() if v["fragile"]]
for nm_ in [k for k, _ in far] + frag:
    hit = [iv for iv in m7.TESTS if m7.tname(iv) == nm_]
    if hit:
        probe_sets[nm_] = hit[:1]
later = [iv for iv in m7.TESTS if iv[0] in ("delete", "gdelete", "swap") and ((iv[1] == "head" and iv[2] > l) or (iv[1] == "mlp" and iv[2] >= l + 1))]
for iv in later[:9]:
    probe_sets[m7.tname(iv)] = [iv]
A3 = {}


def flips(st, delta_fn):
    base = m7.run(X, m7.NET, ("multi", st) if st else None, NDON, m7.net_means, m7.net_marg)[0]
    rw = dict(att={}, mlp={l: (lambda x: mlp(x) + delta_fn(x))}, head={})
    got = m7.run(X, rw, ("multi", st) if st else None, NDON, m7.net_means, m7.net_marg)[0]
    return (got != base).float().mean().item()


def budget(fr):
    """perturbation size (in units of the clean output rms) at which 1 - TOL of answers flip (log-interpolated)"""
    import math
    thr = 1 - TOL
    if fr[0] >= thr:
        return EPS[0]
    for i in range(1, len(EPS)):
        if fr[i] >= thr:
            t_ = (thr - fr[i - 1]) / max(fr[i] - fr[i - 1], 1e-9)
            return round(math.exp(math.log(EPS[i - 1]) + t_ * (math.log(EPS[i]) - math.log(EPS[i - 1]))), 4)
    return None                                                        # never reaches the threshold on the grid


gn = torch.Generator().manual_seed(1)
for nm_, st in probe_sets.items():
    noise = []
    for e in EPS:
        def dn(x, e=e):
            z = torch.randn(x.shape, generator=gn); return z / z.norm(dim=-1, keepdim=True) * e * sig_y
        noise.append(round(flips(st, dn), 4))
    per_dir = []
    for j in range(len(dirs)):
        fr = [round(max(flips(st, lambda x, s=s_, e=e, j=j: (s * e * sig_y * dirs[j]).expand_as(x)) for s_ in (1.0, -1.0)), 4) for e in EPS]
        per_dir.append(budget(fr))
    A3[nm_] = dict(noise_flip=noise, noise_budget=budget(noise), dir_budget=per_dir)
    print("A3", nm_, A3[nm_], flush=True)
print("output direction variance shares", [round(v, 4) for v in (So ** 2 / (So ** 2).sum()).tolist()], "participation ratio", pr(So), flush=True)
rep["A3"] = dict(eps_grid_x_output_rms=EPS, output_dir_var_share=[round(v, 4) for v in (So ** 2 / (So ** 2).sum()).tolist()], regimes=A3)

# ------------------------------------------------------------------------------------------------ A4 simple forms
names = [n_ for n_ in A.key.split(",") if n_ in RC["var"]]
empty = dict(att={}, mlp={}, head={})
tab = m7.build_table(empty, l, names)
forms = {"table[%s] plain" % ",".join(names): tab, "table[%s] + slope per row" % ",".join(names): m7.add_taylor(empty, l, tab, None)}
cnt_vars = [v for v in names if v.startswith("cnt")]
if cnt_vars:
    forms["table[%s] plain, interpolated %s" % (",".join(names), cnt_vars[0])] = dict(tab, interp=cnt_vars[0])
A4 = {}
for fname, tb in forms.items():
    rw = dict(att={}, mlp={l: tb}, head={}); mns, marg = m7.means_for(rw); _, don = m7.run(m7.DON, rw)
    rows = {}
    for nm_, st in probe_sets.items():
        iv = ("multi", st) if st else None
        got, r = m7.run(X, rw, iv, don, mns, marg); base = m7.run(X, m7.NET, iv, NDON, m7.net_means, m7.net_marg)[0]
        x = r[("xin", l)]; err = (r["comps"][("mlp", l)] - mlp(x)).norm(dim=-1).pow(2).mean().sqrt().item() / sig_y
        rows[nm_] = dict(rel_err=round(err, 3), agree=round((got == base).float().mean().item(), 3))
    A4[fname] = rows
    bad = {k: v for k, v in rows.items() if v["agree"] < TOL}
    print("A4", fname, "| failing regimes:", bad, flush=True)
rep["A4"] = A4

# ------------------------------------------------------------------------------------------------ A5 neuron roles
hc = M.act(pre(xc_f)); contrib = (hc[:, :, None] * W_out[None]).norm(dim=-1)        # [rows, NH]
var = {k: v.reshape(-1) for k, v in RC["var"].items() if torch.is_tensor(v) and v.dim() == 2 and not v.dtype.is_floating_point}


def r2(act, keys):
    k = m7.encode([var[n_] for n_ in keys]); u, inv_ = k.unique(return_inverse=True)
    mu_ = torch.zeros(len(u)).index_add_(0, inv_, act) / torch.bincount(inv_).float()
    tot = (act - act.mean()).pow(2).sum().clamp(min=1e-12)
    return round(1 - ((act - mu_[inv_]).pow(2).sum() / tot).item(), 3)


cands = [[n_] for n_ in ("tok", "pos") if n_ in var] + [[n_] for n_ in names if n_ not in ("tok", "pos")] + [names]
other_cnt = [n_ for n_ in var if n_.startswith("cnt") and n_ not in names][:6]
cands += [[n_] for n_ in other_cnt]
A5 = []
for j in range(NH):
    a_ = hc[:, j]
    info = dict(neuron=j, on_freq=round((a_ > 0).float().mean().item(), 3), out_share=round((contrib[:, j].pow(2).sum() / contrib.pow(2).sum()).item(), 4),
                r2={"+".join(k): r2(a_, k) for k in cands} if a_.var() > 1e-10 else {})
    if cnt_vars and a_.var() > 1e-10:
        cv = var[cnt_vars[0]]; info["mean_by_" + cnt_vars[0]] = [round(a_[cv == c_].mean().item(), 3) for c_ in sorted(cv.unique().tolist())]
    A5.append(info)
rep["A5"] = sorted(A5, key=lambda z: -z["out_share"])
print("A5 top neurons:", flush=True)
for info in rep["A5"][:10]:
    print("  ", {k: v for k, v in info.items()}, flush=True)
rep["A5_summary"] = dict(dead=sum(i["on_freq"] == 0 for i in A5), always_on=sum(i["on_freq"] == 1 for i in A5),
                         neurons_for_90pct_output=int((torch.tensor(sorted([i["out_share"] for i in A5], reverse=True)).cumsum(0) < 0.9).sum()) + 1)
rep["seconds"] = round(time.perf_counter() - t0)
json.dump(rep, open(OUT / f"A_dossier_{A.model}_mlp{l}.json", "w"), indent=1, default=str)
print("A5 summary", rep["A5_summary"], "| saved", OUT / f"A_dossier_{A.model}_mlp{l}.json", rep["seconds"], "s", flush=True)
