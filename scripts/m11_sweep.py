"""M11-S: fast sweep of intervention-trained replacements for the LAST-layer MLP (experiment_log M11-S).
Because MLP-l is the last layer and only it is replaced, the twin's answer under any intervention set is
argmax((x + f(x)) W_U + b_U) with x = the network's MLP-l input under that set (unchanged upstream). So we cache x and the
network answers once per intervention set, then score any f in seconds. Atoms that replace MLP-l itself (swap / delete /
gdelete mlp l) use f's own donor output / per-position mean / global mean, as m7.run does for the twin.
Regression targets are the TRUE MLP function mlp(x) (not the overwritten component), CE targets the network answers.
  collect:  python scripts/m11_sweep.py 103 2 --collect
  sweep:    python scripts/m11_sweep.py 103 2 --configs NAME [NAME ...]   (see CONFIGS)"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import torch

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("layer", type=int)
ap.add_argument("--collect", type=int, default=0); ap.add_argument("--configs", nargs="*", default=[])
ap.add_argument("--n_tr", type=int, default=150); ap.add_argument("--n_ev", type=int, default=300)
ap.add_argument("--n_rand", type=int, default=40); ap.add_argument("--out", default="sweep")
A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["m7", A.model, "--n", str(max(A.n_ev, A.n_tr))]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py"); m7 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m7)
except ImportError:
    pass
l = A.layer; sd, M, L, T = m7.sd, m7.M, m7.L, m7.T
assert l == L - 1, "harness is exact only for the last layer"
p = f"blocks.{l}."
W_in, b_in, W_out, b_out = sd[p + "mlp.W_in"], sd[p + "mlp.b_in"], sd[p + "mlp.W_out"], sd[p + "mlp.b_out"]
mlp_fn = lambda z_: M.act(z_ @ W_in + b_in) @ W_out + b_out
WU, bU = sd["unembed.W_U"], sd["unembed.b_U"]
OUT = ROOT / "runs/M11" / A.model; OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / f"sweep_cache_L{l}.pt"
is_mlp_atom = lambda a_: a_[0] in ("swap", "delete", "gdelete") and a_[1] == "mlp" and a_[2] == l

# ------------------------------------------------------------------------------------------------ collect
if A.collect:
    t0 = time.perf_counter()
    singles = [iv for iv in m7.TESTS if iv[0] != "clean"]
    sets = m7.multi_sets(0, 200)
    g = torch.Generator().manual_seed(1)
    groups = {"train_single": [[iv] for iv in singles if iv[0] in ("swap", "delete", "value", "qk")],
              "held_single": [[iv] for iv in singles if iv[0] == "gdelete"],
              "train_pair": sets[2][0::2], "held_pair": sets[2][1::2]}
    for k in sorted(sets):
        if k >= 3:
            groups[f"rand{k}"] = [sets[k][j] for j in torch.randperm(len(sets[k]), generator=g)[:A.n_rand].tolist()]
    # extra coverage pool (different seed; for the 'coverage' training configs): random sets of size 3..8
    extra = m7.multi_sets(7, 60)
    groups["extra_rand"] = [st for k in range(3, 9) for st in extra[k]]
    data = {}
    for split, n in (("tr", A.n_tr), ("ev", A.n_ev)):
        X, D = m7.X[:n], m7.DON[:n]
        _, ndon = m7.run(D, m7.NET)
        data[split] = dict(donor_x=ndon[("xin", l)], groups={})
        for gname, sts in groups.items():
            xs, ans = [], []
            for st in sts:
                a_, r = m7.run(X, m7.NET, ("multi", st), ndon, m7.net_means, m7.net_marg)
                xs.append(r[("xin", l)].half()); ans.append(a_.to(torch.int8))
            data[split]["groups"][gname] = dict(sets=[[m7.tname(a_) for a_ in st] for st in sts],
                                                mlp_atom=[next((a_[0] for a_ in st if is_mlp_atom(a_)), None) for st in sts],
                                                x=torch.stack(xs), ans=torch.stack(ans))
            print(split, gname, len(sts), round(time.perf_counter() - t0), flush=True)
    _, rc = m7.run(m7.ALL[:5000], m7.NET); data["clean_x"] = rc[("xin", l)]
    a_c, _ = m7.run(m7.ALL[:5000], m7.NET); data["clean_ans"] = a_c
    torch.save(data, CACHE); print("saved", CACHE, round(time.perf_counter() - t0), flush=True)
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ replacements
data = torch.load(CACHE)
Xc = data["clean_x"]; xbar = Xc.mean((0, 1)); ybar = mlp_fn(Xc).mean((0, 1))
with torch.enable_grad():
    J = torch.autograd.functional.jacobian(mlp_fn, xbar).T
d = Xc.shape[-1]


class TC(torch.nn.Module):
    """y = [ybar + J (x - xbar)] (skip) + W_dec z;  z = sparse(ReLU(W_enc (x - xbar) + b)).
    sparsity: topk (per row), batchtopk (k * batch over the batch in training, learned threshold at eval), relu (L1)."""
    def __init__(s_, n, k, skip=True, kind="topk"):
        super().__init__(); s_.k, s_.skip, s_.kind = k, skip, kind
        s_.enc = torch.nn.Linear(d, n); s_.dec = torch.nn.Linear(n, d, bias=not skip)
        torch.nn.init.zeros_(s_.dec.weight); s_.register_buffer("thr", torch.zeros(()))

    def pre(s_, x):
        return torch.relu(s_.enc(x - xbar))

    def latents(s_, x, train=False):
        a = s_.pre(x)
        if s_.kind == "topk" and s_.k < a.shape[-1]:
            v, i = a.topk(s_.k, -1); return torch.zeros_like(a).scatter_(-1, i, v)
        if s_.kind == "batchtopk":
            if train:
                flat = a.reshape(-1); kk = s_.k * a.reshape(-1, a.shape[-1]).shape[0]
                th = flat.topk(kk).values[-1]; s_.thr.mul_(0.99).add_(0.01 * th.detach())
                return a * (a >= th)
            return a * (a >= s_.thr)
        return a

    def forward(s_, x, train=False):
        y = s_.dec(s_.latents(x, train))
        return y + (ybar + (x - xbar) @ J if s_.skip else 0)


def readout(x, y):
    return ((x + y) @ WU + bU)[..., 1:, :].argmax(-1)


def margin(x, y, tgt):
    lg = ((x + y) @ WU + bU)[..., 1:, :]
    true = lg.gather(-1, tgt.long()[..., None])[..., 0]
    other = lg.scatter(-1, tgt.long()[..., None], -1e9).amax(-1)
    return true - other


def train_rows(groups_used, split="tr", oversample=None, factor=1):
    """rows (x, true mlp(x), net answer) from the chosen groups; for sets containing an MLP-l atom the network answer
    is not a function of mlp(x) -> drop them from CE (keep for MSE with the true mlp)."""
    Xs, As, Ms = [], [], []
    for gname in groups_used:
        gr = data[split]["groups"][gname]
        for i in range(len(gr["sets"])):
            rep = factor if oversample and any(o in gr["sets"][i] for o in oversample) else 1
            x = gr["x"][i].float()
            a_ = torch.full((x.shape[0], T), -1, dtype=torch.long); a_[:, 1:] = gr["ans"][i].long()
            if gr["mlp_atom"][i] is not None:
                a_[:] = -1
            for _ in range(rep):
                Xs.append(x.reshape(-1, d)); As.append(a_.reshape(-1))
    Xs.append(Xc[:2000].reshape(-1, d)); a_ = torch.full((2000, T), -1, dtype=torch.long); a_[:, 1:] = data["clean_ans"][:2000]
    As.append(a_.reshape(-1))
    Xd = torch.cat(Xs); return Xd, mlp_fn(Xd), torch.cat(As)


def fit(cfg, groups_used):
    Xd, Yd, Ad = train_rows(groups_used, oversample=cfg.get("oversample"), factor=cfg.get("factor", 1))
    tc = TC(cfg.get("n", 32), cfg.get("k", 2), cfg.get("skip", True), cfg.get("kind", "topk"))
    opt = torch.optim.Adam(tc.parameters(), lr=cfg.get("lr", 3e-3)); scale = (Yd - Yd.mean(0)).pow(2).mean()
    g = torch.Generator().manual_seed(cfg.get("seed", 0)); steps = cfg.get("steps", 4000); lam = cfg.get("lam", 0.1)
    l1 = cfg.get("l1", 0.0); aux = cfg.get("aux", 0.0); fired = torch.zeros(tc.enc.out_features)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.enable_grad():
        for step in range(steps):
            i = torch.randint(len(Xd), (4096,), generator=g)
            z = tc.latents(Xd[i], train=True); yh = tc.dec(z) + (ybar + (Xd[i] - xbar) @ J if tc.skip else 0)
            loss = (yh - Yd[i]).pow(2).mean() / scale
            if lam > 0:
                ok = Ad[i] >= 0
                if ok.any():
                    lg = (Xd[i][ok] + yh[ok]) @ WU + bU
                    if cfg.get("margin_loss"):                        # hinge on the logit margin (target margin m)
                        tgt = Ad[i][ok]; tl = lg.gather(-1, tgt[:, None])[:, 0]
                        ot = lg.scatter(-1, tgt[:, None], -1e9).amax(-1)
                        loss = loss + lam * torch.relu(cfg["margin_loss"] - (tl - ot)).mean()
                    else:
                        loss = loss + lam * torch.nn.functional.cross_entropy(lg, Ad[i][ok])
            if l1 > 0:
                loss = loss + l1 * z.sum(-1).mean()
            fired = torch.maximum(fired, (z > 0).any(0).float()) if step % 500 else (z > 0).any(0).float()
            if aux > 0 and tc.kind == "topk":                          # AuxK: dead latents model the residual error
                a_all = tc.pre(Xd[i]); dead = (fired == 0)
                if dead.any():
                    ad = a_all * dead; v, j = ad.topk(min(4 * tc.k, int(dead.sum())), -1)
                    zd = torch.zeros_like(ad).scatter_(-1, j, v)
                    loss = loss + aux * (tc.dec(zd) - (Yd[i] - yh).detach()).pow(2).mean() / scale
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    tc.eval()
    for prm in tc.parameters():
        prm.requires_grad_(False)
    return tc


def neuron_topk(k):
    """the MLP itself, keeping only the k largest |hidden activations| per row (readability baseline in the neuron basis)"""
    def f(x):
        h = M.act(x @ W_in + b_in)
        if k < h.shape[-1]:
            v, i = h.abs().topk(k, -1); h = torch.zeros_like(h).scatter_(-1, i, h.gather(-1, i))
        return h @ W_out + b_out
    return f


def judge(f, nm):
    ev = data["ev"]; rep = {}
    yc = f(Xc); pmean, gmean = yc.mean(0), yc.mean((0, 1))
    ydon = f(ev["donor_x"])
    fvu = ((yc - mlp_fn(Xc)).pow(2).sum(-1).mean() / (mlp_fn(Xc) - mlp_fn(Xc).mean((0, 1))).pow(2).sum(-1).mean()).item()
    rep["clean_agree"] = (readout(Xc, yc) == data["clean_ans"]).float().mean().item(); rep["clean_fvu"] = round(fvu, 5)
    for gname, gr in ev["groups"].items():
        if gname == "extra_rand":
            continue
        ags, worst = [], []
        for i in range(len(gr["sets"])):
            x = gr["x"][i].float(); B = x.shape[0]
            at = gr["mlp_atom"][i]
            y = f(x) if at is None else (ydon[:B] if at == "swap" else (pmean if at == "delete" else gmean).expand_as(x))
            ag = (readout(x, y) == gr["ans"][i].long()).float().mean().item(); ags.append(ag)
        x_ = sum(a_ >= m7.TOL for a_ in ags); n_ = len(ags)
        rep[gname] = dict(n=n_, mean=round(sum(ags) / n_, 4), min=round(min(ags), 4), pass_share=round(x_ / n_, 4),
                          cp99=round(m7.cp_lower(x_, n_), 4),
                          worst=[(round(ags[j], 3), " + ".join(gr["sets"][j])) for j in sorted(range(n_), key=lambda j: ags[j])[:3]])
    return rep


TRAIN = ["train_single", "train_pair"]
L2H0D = ["delete head 2 0", "gdelete head 2 0"]
CONFIGS = {
    "exact": dict(fn="exact"), "baseline": dict(fn="baseline"),
    "neuron_k4": dict(fn="neuron", k=4), "neuron_k8": dict(fn="neuron", k=8), "neuron_k16": dict(fn="neuron", k=16),
    "ref_n32k2": dict(n=32, k=2), "ref_n64k4": dict(n=64, k=4),
    # CE weight
    "lam0_n32k2": dict(n=32, k=2, lam=0.0), "lam1_n32k2": dict(n=32, k=2, lam=1.0), "lam10_n32k2": dict(n=32, k=2, lam=10.0),
    "margin2_n32k2": dict(n=32, k=2, lam=1.0, margin_loss=2.0),
    # sparsity frontier
    "n16k1": dict(n=16, k=1, lam=1.0), "n32k1": dict(n=32, k=1, lam=1.0), "n64k1": dict(n=64, k=1, lam=1.0),
    "n128k1": dict(n=128, k=1, lam=1.0), "n64k2": dict(n=64, k=2, lam=1.0), "n128k2": dict(n=128, k=2, lam=1.0),
    "n64k8": dict(n=64, k=8, lam=1.0), "n256k4": dict(n=256, k=4, lam=1.0),
    # training-distribution coverage
    "clean_only_n32k2": dict(n=32, k=2, lam=1.0, groups=[]),
    "cover_n32k2": dict(n=32, k=2, lam=1.0, groups=TRAIN + ["extra_rand"]),
    "oracle_n32k2": dict(n=32, k=2, lam=1.0, groups=TRAIN + ["held_single", "held_pair", "extra_rand"], oracle=1),
    # architecture / optimisation
    "noskip_n32k2": dict(n=32, k=2, lam=1.0, skip=False), "noskip_n64k4": dict(n=64, k=4, lam=1.0, skip=False),
    "btk_n32k2": dict(n=32, k=2, lam=1.0, kind="batchtopk"), "aux_n64k2": dict(n=64, k=2, lam=1.0, aux=1 / 32),
    "long_n32k2": dict(n=32, k=2, lam=1.0, steps=16000),
    # M11-S2 focus on the L2H0-deletion regime (near-tie answers)
    "focus_n64k2": dict(n=64, k=2, lam=10.0, oversample=L2H0D, factor=10, steps=8000),
    "focus_m_n64k2": dict(n=64, k=2, lam=10.0, margin_loss=4.0, oversample=L2H0D, factor=10, steps=8000),
    "focus_n128k4": dict(n=128, k=4, lam=10.0, oversample=L2H0D, factor=10, steps=8000),
    "focus_n256k8": dict(n=256, k=8, lam=10.0, oversample=L2H0D, factor=10, steps=12000),
    "focus_cover_n128k4": dict(n=128, k=4, lam=10.0, oversample=L2H0D, factor=10, steps=8000, groups=TRAIN + ["extra_rand"]),
}

res_all = {}
for nm in A.configs:
    cfg = CONFIGS[nm]; t0 = time.perf_counter()
    if cfg.get("fn") == "exact":
        f, info = mlp_fn, {}
    elif cfg.get("fn") == "baseline":
        f, info = (lambda x: ybar + (x - xbar) @ J), {}
    elif cfg.get("fn") == "neuron":
        f, info = neuron_topk(cfg["k"]), dict(d_mlp=W_in.shape[1])
    else:
        tc = fit(cfg, cfg.get("groups", TRAIN)); f = lambda x, tc=tc: tc(x)
        zc = tc.latents(Xc); alive = (zc > 0).reshape(-1, zc.shape[-1]).any(0)
        info = dict(alive_clean=int(alive.sum()), l0_clean=round((zc > 0).float().sum(-1).mean().item(), 3))
    r = judge(f, nm); r.update(info, cfg={k_: v_ for k_, v_ in cfg.items() if k_ != "groups"}, seconds=round(time.perf_counter() - t0))
    if "groups" in cfg:
        r["train_groups"] = cfg["groups"]
    res_all[nm] = r
    short = {g_: (r[g_]["pass_share"], r[g_]["min"]) for g_ in r if isinstance(r[g_], dict) and "pass_share" in r[g_]}
    print(nm, "clean", round(r["clean_agree"], 4), "fvu", r["clean_fvu"], info, json.dumps(short), r["seconds"], "s", flush=True)
    json.dump(res_all, open(OUT / f"{A.out}.json", "w"), indent=1)
