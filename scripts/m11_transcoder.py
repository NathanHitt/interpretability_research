"""M11: intervention-trained transcoder for one MLP (experiment_log M11).
Replaces MLP-l by   y = b + J (x - xbar) + W_dec z,   z = TopK(ReLU(W_enc (x - xbar) + b_enc))
(b, J = the table+slope baseline: clean mean output and the MLP Jacobian at the clean mean input, kept fixed; the sparse
latents z model the residual). Training data = (MLP-l input, network MLP-l output, network logits) collected from the
NETWORK run under the TRAIN split of the intervention suite; loss = output MSE + lam * CE(network answers) on the
readout (exact when MLP-l is the last layer; otherwise MSE only). Judged by plugging it into the twin (m7 run) on the
full single suite and the multi suite, reported separately for train / held-out intervention types.
Split: train = clean, swap, delete (per-position), value, qk singles + even-indexed pairs; held-out = gdelete singles,
odd-indexed pairs, all random sets of size >= 3.
usage: python scripts/m11_transcoder.py <model> <layer> [--n_lat 32] [--k 2] [--steps 4000] [--lam 0.1] [--n_in 150]"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import torch

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("layer", type=int)
ap.add_argument("--n_lat", type=int, default=32); ap.add_argument("--k", type=int, default=2); ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--lam", type=float, default=0.1); ap.add_argument("--n_in", type=int, default=150); ap.add_argument("--tag", default="")
ap.add_argument("--baseline_only", type=int, default=0)
A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["m7", A.model, "--n", "1000"]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py"); m7 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m7)
except ImportError:
    pass
t0 = time.perf_counter(); l = A.layer; sd, M, L = m7.sd, m7.M, m7.L
last = l == L - 1
p = f"blocks.{l}."
mlp_fn = lambda z_: M.act(z_ @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]

# ------------------------------------------------------------------------------------------------ split
singles = [iv for iv in m7.TESTS if iv[0] != "clean"]
train_singles = [iv for iv in singles if iv[0] in ("swap", "delete", "value", "qk")]
held_singles = [iv for iv in singles if iv[0] == "gdelete"]
sets = m7.multi_sets(0, 200)
train_pairs, held_pairs = sets[2][0::2], sets[2][1::2]
held_multi = {k: v for k, v in sets.items() if k >= 3}

# ------------------------------------------------------------------------------------------------ data from the network
Xtr, Dtr = m7.X[:A.n_in], m7.DON[:A.n_in]
_, ndon = m7.run(Dtr, m7.NET)
XS, YS, LG = [], [], []


def collect(iv):
    _, r = m7.run(Xtr, m7.NET, iv, ndon, m7.net_means, m7.net_marg)
    x = r[("xin", l)]; y = r["comps"][("mlp", l)]
    XS.append(x.reshape(-1, x.shape[-1])); YS.append(y.reshape(-1, y.shape[-1]))
    if last:
        LG.append(((x + y) @ sd["unembed.W_U"] + sd["unembed.b_U"]).argmax(-1).reshape(-1))


collect(None)
for iv in train_singles:
    collect(iv)
for st in train_pairs:
    collect(("multi", st))
Xd, Yd = torch.cat(XS), torch.cat(YS); Ld = torch.cat(LG) if last else None
print(f"data: {len(Xd)} rows from {1 + len(train_singles) + len(train_pairs)} interventions x {A.n_in} inputs x T", flush=True)

# baseline pieces (fixed): clean mean input / output and the Jacobian at the clean mean input
_, rc = m7.run(m7.ALL[:5000], m7.NET)
xbar = rc[("xin", l)].mean((0, 1)); ybar = rc["comps"][("mlp", l)].mean((0, 1))
with torch.enable_grad():
    J = torch.autograd.functional.jacobian(mlp_fn, xbar).T          # [d_in, d_out]
d = Xd.shape[1]


class TC(torch.nn.Module):
    def __init__(s_, n, k):
        super().__init__(); s_.k = k
        s_.enc = torch.nn.Linear(d, n); s_.dec = torch.nn.Linear(n, d, bias=False)
        torch.nn.init.zeros_(s_.dec.weight)

    def latents(s_, x):
        a = torch.relu(s_.enc(x - xbar))
        if s_.k < a.shape[-1]:
            v, i = a.topk(s_.k, -1); a = torch.zeros_like(a).scatter_(-1, i, v)
        return a

    def forward(s_, x):
        return ybar + (x - xbar) @ J + s_.dec(s_.latents(x))


def baseline(x):
    return ybar + (x - xbar) @ J


# ------------------------------------------------------------------------------------------------ train
tc = TC(A.n_lat, A.k)
if not A.baseline_only:
    opt = torch.optim.Adam(tc.parameters(), lr=3e-3); scale = (Yd - Yd.mean(0)).pow(2).mean()
    g = torch.Generator().manual_seed(0)
    with torch.enable_grad():
        for step in range(A.steps):
            i = torch.randint(len(Xd), (4096,), generator=g)
            yh = tc(Xd[i]); loss = (yh - Yd[i]).pow(2).mean() / scale
            if last and A.lam > 0:
                lg = (Xd[i] + yh) @ sd["unembed.W_U"] + sd["unembed.b_U"]
                loss = loss + A.lam * torch.nn.functional.cross_entropy(lg, Ld[i])
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 1000 == 0 or step == A.steps - 1:
                print(f"  step {step} loss {loss.item():.4f}", flush=True)
tc.eval()
for prm in tc.parameters():
    prm.requires_grad_(False)

# ------------------------------------------------------------------------------------------------ judge in the twin
fn = baseline if A.baseline_only else (lambda x: tc(x))
rw = dict(att={}, mlp={l: fn}, head={})
res = m7.evaluate(rw)
split = lambda nm: "train" if nm.split()[0] in ("clean", "swap", "delete", "value", "qk") else "held-out"
by = {}
for nm, v in res.items():
    by.setdefault(split(nm), []).append(v[0])
summ = dict(model=A.model, layer=l, n_lat=A.n_lat, k=A.k, lam=A.lam, baseline_only=A.baseline_only,
            clean=m7.clean_agree(rw),
            singles={s_: dict(n=len(v), passing=sum(x >= m7.TOL for x in v), min=round(min(v), 4)) for s_, v in by.items()},
            failing={k_: v_ for k_, v_ in res.items() if v_[0] < m7.TOL})
print(json.dumps(summ, indent=1), flush=True)
Xm, Dm = m7.X[:1000], m7.DON[:1000]
mns, marg = m7.means_for(rw); _, don = m7.run(Dm, rw); _, nd2 = m7.run(Dm, m7.NET)
ans = lambda rw_, dn, mn, mg: (lambda st_: m7.run(Xm, rw_, ("multi", st_), dn, mn, mg)[0])
print("held-out pairs and random sets:", flush=True)
summ["multi_heldout"] = m7.multi_suite(ans(rw, don, mns, marg), ans(m7.NET, nd2, m7.net_means, m7.net_marg), {2: held_pairs, **held_multi})
print("train pairs:", flush=True)
summ["multi_train"] = m7.multi_suite(ans(rw, don, mns, marg), ans(m7.NET, nd2, m7.net_means, m7.net_marg), {2: train_pairs})

# ------------------------------------------------------------------------------------------------ readability of the latents
if not A.baseline_only:
    _, rc2 = m7.run(m7.ALL[:5000], m7.NET)
    xc = rc2[("xin", l)]; z = tc.latents(xc)                       # [B, T, n]
    lat = []
    for j in range(A.n_lat):
        a = z[..., j]; f = (a > 0).float().mean().item()
        if f == 0:
            continue
        info = dict(latent=j, freq_clean=round(f, 4), freq_by_pos=[round(x, 3) for x in (a > 0).float().mean(0).tolist()])
        push = (tc.dec.weight[:, j] @ sd["unembed.W_U"]); info["pushes"] = push.topk(3).indices.tolist()
        lat.append(info)
    Xa = Xd; za = tc.latents(Xa)
    summ["latents"] = lat; summ["active_under_interventions"] = int((za > 0).any(0).sum())
    summ["mean_active_per_position_interv"] = round((za > 0).float().sum(-1).mean().item(), 3)
summ["seconds"] = round(time.perf_counter() - t0)
out = ROOT / "runs/M11" / A.model; out.mkdir(parents=True, exist_ok=True)
json.dump(summ, open(out / f"tc_L{l}_n{A.n_lat}_k{A.k}{'_baseline' if A.baseline_only else ''}{A.tag}.json", "w"), indent=1, default=str)
print("saved", out, flush=True)
