"""M7: admissible rewrites by construction (experiment_log M7).
A readable rewrite (hard positional / uniform attention, MLP table on named variables, MLP constant) is accepted only if
it is lossless on clean inputs AND every intervention test still passes (network vs twin) with all rewrites accepted so
far; accepted tables must also pass the table-row edit suite. Otherwise the component stays a function.
usage: python scripts/m7_admissible.py <model> [--n 3000] -> runs/M7/<model>/admissible.json"""
import argparse, itertools, json, math, sys, time
from pathlib import Path
import torch
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--frag_rel", type=float, default=0.1); ap.add_argument("--frag_share", type=float, default=0.05)
ap.add_argument("--robust_min", type=float, default=0.98)
ap.add_argument("--tol", type=float, default=0.9); ap.add_argument("--max_try", type=int, default=6)
ap.add_argument("--multi", type=int, default=0, help="1 = run the multi-intervention suite on the final twin")
ap.add_argument("--replay", default="", help="admissible.json: rebuild its accepted rewrites, skip the greedy search")
ap.add_argument("--n_random", type=int, default=200); ap.add_argument("--n_multi_in", type=int, default=1000)
ap.add_argument("--head_tables", type=int, default=1); ap.add_argument("--soft", type=int, default=1); ap.add_argument("--tag", default="")
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb)
torch.set_grad_enabled(False); t0 = time.perf_counter()
c_, sd, cfg, ALL = lb.i5.setup(a.model); M = lb.TLForward(sd, cfg); T = ALL.shape[1]; L, H = M.L, M.H
gen = torch.Generator().manual_seed(0); idx = torch.randperm(ALL.shape[0], generator=gen)
X, DON = ALL[idx[:a.n]], ALL[idx[a.n:2 * a.n]]
E, Pp = sd["embed.W_E"], sd["pos_embed.W_pos"][:T]
TOKS = sorted(set(ALL[:, 1:].flatten().tolist())); BOS = int(ALL[0, 0])
MASK = torch.tril(torch.ones(T, T, dtype=torch.bool)) if M.causal else torch.ones(T, T, dtype=torch.bool)
TOL = a.tol
POS = torch.arange(T)
NV = int(ALL.max()) + 1; OH = torch.eye(NV)


# ------------------------------------------------------------------------------------------------ forward with rewrites
def run(tk, rw, iv=None, donor=None, means=None, marg=None, sd_=None):
    """rw = dict(att={(l,h): P[T,T]}, mlp={l: dict(vars=[names], keys=Tensor[K], rows=Tensor[K,d])}).
    iv: ('swap','head',l,h) ('swap','mlp',l) ('delete','head',l,h) ('delete','mlp',l) ('value',l,h,c) ('qk',side,l,h,src).
    donor / means: records from other runs. marg: clean marginals of variables. Returns answers, record."""
    s = sd_ or sd
    B = tk.shape[0]
    ivs = list(iv[1]) if iv and iv[0] == "multi" else ([iv] if iv else [])     # ('multi', [iv, ...]) = applied together
    comps = {"wte": s["embed.W_E"][tk], "wpe": s["pos_embed.W_pos"][:T].expand(B, T, -1)}
    x = comps["wte"] + comps["wpe"]
    var = {"tok": tk, "pos": POS.expand(B, T)}; marginalised = set(); rec = dict(comps=comps, var=var, A={})
    for l in range(L):
        p = f"blocks.{l}."
        xq = x.unsqueeze(2).expand(B, T, H, -1).clone(); xk = xq.clone()
        for iv in ivs:
            if iv[0] == "qk" and iv[2] == l:
                side, h, src = iv[1], iv[3], iv[4]
                tgt = xq if side == "q" else xk
                tgt[:, :, h] = x - comps[src] + means["gmean"][src]
        q = torch.einsum("bphd,hde->bphe", xq, s[p + "attn.W_Q"]) + s[p + "attn.b_Q"]
        k = torch.einsum("bphd,hde->bphe", xk, s[p + "attn.W_K"]) + s[p + "attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, s[p + "attn.W_V"]) + s[p + "attn.b_V"]
        S = (torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"]))
        A = S.masked_fill(~MASK, float("-inf")).softmax(-1)
        rec[("S", l)] = S
        for (l_, h_), P in rw["att"].items():
            if l_ == l:
                A[:, h_] = P(S[:, h_]) if callable(P) else P      # callable: attention as a function of the scores
        rec["A"][l] = A
        ho = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", A, v), s[p + "attn.W_O"])
        if l == 0:                                              # head variables (layer-0 heads read tokens directly)
            for h in range(H):
                var[f"ptr{h}"] = tk.gather(1, A[:, h].argmax(-1))
                var[f"ptrw{h}"] = torch.einsum("bqk,bkv->bqv", A[:, h], OH[tk])    # attention mass per token value
                w = A[:, h, :, 1:] / A[:, h, :, 1:].sum(-1, keepdim=True).clamp(min=1e-9)
                for t in TOKS:
                    cf = (w * (tk[:, None, 1:] == t).float()).sum(-1).mul(T - 1)
                    var[f"cntf{h}_{t}"] = cf; var[f"cnt{h}_{t}"] = cf.round().long()
        for iv in ivs:
            if not (iv[0] == "value" and iv[1] == l):
                continue
            h, cc = iv[2], iv[3]
            u = lambda t_: (s["embed.W_E"][t_] @ s[p + "attn.W_V"][h]) @ s[p + "attn.W_O"][h]
            cur = A[:, h] @ ((s["embed.W_E"][tk] @ s[p + "attn.W_V"][h]) @ s[p + "attn.W_O"][h])
            wb = A[:, h, :, 0:1]; ho[:, :, h] += wb * u(BOS) + (1 - wb) * u(cc) - cur
            if l == 0:
                var[f"ptr{h}"] = torch.full_like(tk, cc)
                w_ = torch.zeros(B, T, NV); w_[..., BOS] = wb[..., 0]; w_[..., cc] += 1 - wb[..., 0]; var[f"ptrw{h}"] = w_
                for t in TOKS:
                    var[f"cnt{h}_{t}"] = torch.full_like(tk, (T - 1) if t == cc else 0); var[f"cntf{h}_{t}"] = var[f"cnt{h}_{t}"].float()
        for iv in ivs:
            if not (iv[0] in ("swap", "delete", "gdelete") and iv[1] == "head" and iv[2] == l):
                continue
            h = iv[3]
            if iv[0] == "swap":
                ho[:, :, h] = donor["comps"][("head", l, h)]
                if l == 0:
                    for nm in [f"ptr{h}", f"ptrw{h}"] + [f"cnt{h}_{t}" for t in TOKS] + [f"cntf{h}_{t}" for t in TOKS]:
                        var[nm] = donor["var"][nm]
            else:                                                  # delete: per-position mean; gdelete: global mean
                ho[:, :, h] = means["pmean" if iv[0] == "delete" else "gdm"][("head", l, h)]
                if l == 0:
                    marginalised |= {f"ptr{h}"} | {f"cnt{h}_{t}" for t in TOKS} | {f"cntf{h}_{t}" for t in TOKS}
        hit_heads = {iv[3] for iv in ivs if iv[0] in ("swap", "delete", "gdelete") and iv[1] == "head" and iv[2] == l}
        for (l_, h_), tab_ in rw.get("head", {}).items():
            if l_ == l and h_ not in hit_heads:
                ho[:, :, h_] = lookup(tab_, var, marginalised, marg, B)
        for h in range(H):
            comps[("head", l, h)] = ho[:, :, h]
        xm = x + ho.sum(2) + s[p + "attn.b_O"]
        hid = M.act(xm @ s[p + "mlp.W_in"] + s[p + "mlp.b_in"]); m = hid @ s[p + "mlp.W_out"] + s[p + "mlp.b_out"]
        rec[("hid", l)] = hid; rec[("xin", l)] = xm
        if l in rw["mlp"]:
            m = rw["mlp"][l](xm) if callable(rw["mlp"][l]) else lookup(rw["mlp"][l], var, marginalised, marg, B, xm, rec)
        for iv in ivs:
            if iv[0] == "edit_mlp" and iv[1] == l:                  # program edit applied as an activation intervention
                m = iv[2](m, xm, var)
            if iv[0] in ("swap", "delete", "gdelete") and iv[1] == "mlp" and iv[2] == l:
                m = donor["comps"][("mlp", l)] if iv[0] == "swap" else means["pmean" if iv[0] == "delete" else "gdm"][("mlp", l)].expand_as(m)
        comps[("mlp", l)] = m
        x = xm + m
    return (x @ s["unembed.W_U"] + s["unembed.b_U"])[:, 1:].argmax(-1), rec


def encode(vals):
    k = torch.zeros_like(vals[0])
    for v_ in vals:
        k = k * 100 + v_
    return k


def lookup(tab, var, marginalised, marg, B, xm=None, rec=None):
    """table value per (input, position); variables that were deleted are averaged out over their clean marginal.
    tab['interp'] = name of a count variable read CONTINUOUSLY (linear interpolation between its integer rows);
    tab['taylor'] = (xbar[K, d], J[K, d, d], part): add J_k (x - xbar_k), x = MLP input (part 'all') or L0H<h> output."""
    if tab.get("interp"):
        nm = tab["interp"]; cf = var["cntf" + nm[3:]]
        if nm in marginalised:
            return lookup(dict(tab, interp=None), var, marginalised, marg, B, xm, rec)
        lo = cf.floor().clamp(min=0, max=T - 1).long(); fr = (cf - lo.float()).clamp(0, 1)[..., None]
        hi = (lo + 1).clamp(max=T - 1)
        v1 = dict(var); v1[nm] = lo; v2 = dict(var); v2[nm] = hi
        sub = dict(tab, interp=None)
        return (1 - fr) * lookup(sub, v1, marginalised, marg, B, xm, rec) + fr * lookup(sub, v2, marginalised, marg, B, xm, rec)
    names = tab["vars"]
    if not names:
        return tab["rows"][0].expand(B, T, -1)
    choices = []
    for nm in names:
        if tab.get("soft") == nm and nm not in marginalised:
            j = names.index(nm); div = 100 ** (len(names) - 1 - j); vals = ((tab["keys"] // div) % 100).unique().tolist()
            W = var["ptrw" + nm[3:]]
            choices.append([(torch.full((B, T), int(vv)), W[..., int(vv)]) for vv in vals]); continue
        if nm in marginalised:
            vals, pr = marg[nm]; choices.append([(torch.full((B, T), int(vv)), float(pp)) for vv, pp in zip(vals, pr)])
        else:
            choices.append([(var[nm], 1.0)])
    out = 0.0
    for combo in itertools.product(*choices):
        key = encode([cv for cv, _ in combo]); w = 1.0
        for _, pw in combo:
            w = w * (pw[..., None] if torch.is_tensor(pw) else pw)
        i = torch.searchsorted(tab["keys"], key).clamp(max=len(tab["keys"]) - 1)
        hit = tab["keys"][i] == key
        row = torch.where(hit[..., None], tab["rows"][i], tab["mean"])
        if tab.get("taylor") is not None:
            xbar, J, part = tab["taylor"]
            xx = xm if part == "all" else rec["comps"][part]
            row = row + torch.where(hit[..., None], torch.einsum("btd,btde->bte", xx - xbar[i], J[i]), torch.zeros_like(row))
        out = out + w * row
    return out


def build_table(rw, l, names):
    """rows = mean clean MLP-l output (current twin, MLP l as function) per key over ALL inputs"""
    _, r = run(ALL, rw)
    m = r["comps"][("mlp", l)]; d = m.shape[-1]
    if not names:
        mu = m.reshape(-1, d).mean(0); return dict(vars=[], keys=torch.zeros(1, dtype=torch.long), rows=mu[None], mean=mu)
    key = encode([r["var"][nm] for nm in names]).reshape(-1)
    u, inv = key.unique(return_inverse=True)
    rows = torch.zeros(len(u), d).index_add_(0, inv, m.reshape(-1, d)) / torch.bincount(inv).float()[:, None]
    return dict(vars=list(names), keys=u, rows=rows, mean=m.reshape(-1, d).mean(0))


def build_head_table(rw, l, h, names):
    """rows = mean clean output of head (l,h) per key"""
    _, r = run(ALL, rw)
    m = r["comps"][("head", l, h)]; d = m.shape[-1]
    if not names:
        mu = m.reshape(-1, d).mean(0); return dict(vars=[], keys=torch.zeros(1, dtype=torch.long), rows=mu[None], mean=mu)
    key = encode([r["var"][nm] for nm in names]).reshape(-1)
    u, inv = key.unique(return_inverse=True)
    rows = torch.zeros(len(u), d).index_add_(0, inv, m.reshape(-1, d)) / torch.bincount(inv).float()[:, None]
    return dict(vars=list(names), keys=u, rows=rows, mean=m.reshape(-1, d).mean(0))


def build_soft_table(rw, l, names, soft):
    """MLP-l output = sum_v attn_mass(v) * TABLE[other vars, v]: rows solved by least squares per value of the other
    variables (the pointer variable is read through the head's attention, not its argmax)"""
    _, r = run(ALL, rw)
    m = r["comps"][("mlp", l)]; d = m.shape[-1]; W = r["var"]["ptrw" + soft[3:]].reshape(-1, NV); m = m.reshape(-1, d)
    others = [n_ for n_ in names if n_ != soft]
    ok_ = encode([r["var"][n_] for n_ in others]).reshape(-1) if others else torch.zeros(len(m), dtype=torch.long)
    vals = sorted(r["var"][soft].unique().tolist()); keys, rows = [], []
    for g in ok_.unique():
        sel = ok_ == g; Wg = W[sel][:, vals]
        R = torch.linalg.lstsq(Wg, m[sel], driver="gelsd").solution      # [len(vals), d]
        for j_, vv in enumerate(vals):
            parts = []; rest = int(g)
            # key = encode(names in order) with soft value inserted
            kv = {soft: vv}
            for n_ in reversed(others):
                kv[n_] = rest % 100; rest //= 100
            keys.append(encode([torch.tensor(kv[n_]) for n_ in names]).item()); rows.append(R[j_])
    order = torch.tensor(keys).argsort()
    return dict(vars=list(names), keys=torch.tensor(keys)[order], rows=torch.stack(rows)[order], mean=m.mean(0), soft=soft)


def add_taylor(rw, l, tab, slope_by):
    """table + first-order offset J (x - xbar_k): xbar_k = mean MLP-l input per key, J = MLP-l Jacobian at xbar_k
    (from the weights, nothing fitted). slope_by: None = one slope per key, or a variable name = slopes averaged over
    keys sharing that variable's value."""
    _, r = run(ALL, rw)
    x = r[("xin", l)]; d = x.shape[-1]
    key = encode([r["var"][nm] for nm in tab["vars"]]).reshape(-1)
    i = torch.searchsorted(tab["keys"], key); K = len(tab["keys"])
    xbar = torch.zeros(K, d).index_add_(0, i, x.reshape(-1, d)) / torch.bincount(i, minlength=K).float()[:, None]
    p = f"blocks.{l}."
    f = lambda z: M.act(z @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]
    with torch.enable_grad():
        J = torch.stack([torch.autograd.functional.jacobian(f, xbar[k_]).T for k_ in range(K)])
    if slope_by is not None:
        j = tab["vars"].index(slope_by); div = 100 ** (len(tab["vars"]) - 1 - j)
        grp = (tab["keys"] // div) % 100
        for g in grp.unique():
            J[grp == g] = J[grp == g].mean(0)
    return dict(tab, taylor=(xbar, J, "all"), slope_by=slope_by)


# ------------------------------------------------------------------------------------------------ tests
NET = dict(att={}, mlp={})
_, rclean = run(ALL[:5000], NET)
GMEAN = {k_: v_.mean((0, 1)) for k_, v_ in rclean["comps"].items()}


def means_for(rw):
    _, r = run(ALL[:5000], rw)
    pm = {k_: v_.mean(0) for k_, v_ in r["comps"].items() if isinstance(k_, tuple)}
    gdm = {k_: v_.mean((0, 1)) for k_, v_ in r["comps"].items() if isinstance(k_, tuple)}
    marg = {}
    for nm, v_ in r["var"].items():
        if nm in ("tok", "pos"):
            continue
        vals, cnt = v_.reshape(-1).unique(return_counts=True); marg[nm] = (vals.tolist(), (cnt.float() / cnt.sum()).tolist())
    return dict(pmean=pm, gmean=GMEAN, gdm=gdm), marg


comps_all = [("head", l, h) for l in range(L) for h in range(H)] + [("mlp", l) for l in range(L)]
TESTS = [("clean",)]
TESTS += [("swap",) + c for c in comps_all] + [("delete",) + c for c in comps_all]
TESTS += [("gdelete",) + c for c in comps_all]                # global-mean deletion (2026-12-06, reviewer Q)
TESTS += [("value", 0, h, t) for h in range(H) for t in TOKS]
for l in range(L):
    srcs = ["wte", "wpe"] + [("head", l2, h2) for l2 in range(l) for h2 in range(H)] + [("mlp", l2) for l2 in range(l)]
    TESTS += [("qk", sd_, l, h, src) for h in range(H) for sd_ in "qk" for src in srcs]
tname = lambda iv: " ".join(str(x_) if not isinstance(x_, tuple) else "".join(map(str, x_)) for x_ in iv)

# ------------------------------------------------------------------------------------------------ fragility (M12, wired in)
def margin_of(rec):
    """network logit margin (top-1 minus top-2) at every answer position, from a run record"""
    xf = rec[("xin", L - 1)] + rec["comps"][("mlp", L - 1)]
    t2 = ((xf @ sd["unembed.W_U"] + sd["unembed.b_U"])[:, 1:]).topk(2, -1).values
    return t2[..., 0] - t2[..., 1]


net_means, net_marg = means_for(NET)
_, net_don = run(DON, NET)
NET_ANS, NET_MARGIN = {}, {}
for iv in TESTS:
    NET_ANS[tname(iv)], r_ = run(X, NET, None if iv[0] == "clean" else iv, net_don, net_means, net_marg)
    NET_MARGIN[tname(iv)] = margin_of(r_)
EPS = a.frag_rel * NET_MARGIN["clean"].median().item()            # near-tie threshold (absolute logits)
FRAG = {}
for nm_, mg_ in NET_MARGIN.items():
    f_ = mg_.flatten()
    FRAG[nm_] = dict(near_tie=round((f_ < EPS).float().mean().item(), 4), fragile=bool((f_ < EPS).float().mean().item() >= a.frag_share),
                     budget=round(torch.quantile(f_, 1 - TOL).item(), 3))
print(a.model, "tests", len(TESTS), "seconds", round(time.perf_counter() - t0), "| near-tie eps %.2f" % EPS,
      "| fragile tests", {k_: (v_["near_tie"], v_["budget"]) for k_, v_ in FRAG.items() if v_["fragile"]}, flush=True)


def classify(ans, net_ans, net_margin):
    """split agreement into rows where the network answer is a near-tie (margin < EPS) and robust rows"""
    tie = net_margin < EPS; ok = ans == net_ans
    return dict(robust_agree=round(ok[~tie].float().mean().item(), 4) if (~tie).any() else 1.0,
                tie_agree=round(ok[tie].float().mean().item(), 4) if tie.any() else 1.0,
                tie_share=round(tie.float().mean().item(), 4))


def fail_class(d):
    """precision failure: robust rows agree (>= robust_min), disagreement sits in near-ties. structural: otherwise"""
    return "precision" if d["robust_agree"] >= a.robust_min else "structural"


DIAG = {}                                                           # test -> classify() of the last evaluate()


def fails_of(res):
    """failing tests: [agreement, all-positions agreement, class, robust-row agreement, near-tie share]"""
    return {k_: [round(v_[0], 3), round(v_[1], 3), fail_class(DIAG[k_]), DIAG[k_]["robust_agree"], DIAG[k_]["tie_share"]]
            for k_, v_ in res.items() if v_[0] < TOL}


def verdict_of(fails):
    ns = sum(v_[2] == "structural" for v_ in fails.values())
    return f"rejected: {len(fails)} tests fail ({ns} structural, {len(fails) - ns} precision)"


def net_ans_margin(tk, st_, ndon):
    a_, r_ = run(tk, NET, ("multi", st_), ndon, net_means, net_marg); return a_, margin_of(r_)


def evaluate(rw, stop_below=None):
    mns, marg = means_for(rw); _, don = run(DON, rw)
    res = {}
    for iv in TESTS:
        ans = run(X, rw, None if iv[0] == "clean" else iv, don, mns, marg)[0]; n = NET_ANS[tname(iv)]
        res[tname(iv)] = ((ans == n).float().mean().item(), (ans == n).all(1).float().mean().item())
        DIAG[tname(iv)] = classify(ans, n, NET_MARGIN[tname(iv)])
        if stop_below is not None and res[tname(iv)][0] < stop_below and iv[0] != "clean":
            pass
    return res


def clean_agree(rw):
    ans, _ = run(ALL, rw); net, _ = run(ALL, NET)
    return (ans == net).float().mean().item(), (ans == net).all(1).float().mean().item()


# ------------------------------------------------------------------------------------------------ candidates
_, rA = run(ALL, NET)
head_kind = {}
for h in range(H):
    head_kind[h] = "ptr" if rA["A"][0][:, h, 1:].amax(-1).mean().item() >= 0.5 else "cnt"
print("layer-0 head kinds", head_kind, flush=True)


def att_candidates(l, h, rw):
    _, r = run(ALL, rw); A = r["A"][l][:, h]; out = []
    am = A.argmax(-1); mode = am.mode(0).values                      # [T]
    # consistency / mass on answer positions only (the BOS row is never read); lossless + tests decide acceptance
    cons = (am == mode)[:, 1:].float().mean().item(); mass = A.gather(-1, mode.expand(A.shape[0], T)[..., None])[:, 1:].mean().item()
    if cons >= 0.95:
        P = torch.zeros(T, T); P[POS, mode] = 1; out.append((f"hard positional {mode.tolist()} (cons {cons:.3f}, mass {mass:.3f})", P))
    Pu = MASK.float().clone(); Pu[:, 0] = 0
    bos = A[:, :, 0].mean(0)
    Pu = Pu / Pu.sum(-1, keepdim=True).clamp(min=1e-9) * (1 - bos)[:, None]; Pu[:, 0] = bos; Pu[0] = 0; Pu[0, 0] = 1
    tv = ((A - Pu).abs().sum(-1) / 2)[:, 1:].mean().item()
    if tv <= 0.05:
        out.append((f"uniform over real tokens (BOS share kept, TV {tv:.3f})", Pu))
    return out


def var_names():
    names = ["tok", "pos"]
    for h in range(H):
        names += [f"ptr{h}"] if head_kind[h] == "ptr" else [f"cnt{h}_{t}" for t in TOKS]
    return names


def mlp_candidates(l, rw):
    names = var_names(); sets = [()] + [(n_,) for n_ in names] + list(itertools.combinations(names, 2))
    _, r = run(ALL, rw)
    sized = []
    for st in sets:
        nk = 1 if not st else len(encode([r["var"][n_] for n_ in st]).unique())
        sized.append((nk, st))
    return sorted(sized)


def passes(res):
    return all(v[0] >= TOL for v in res.values())


REACH_MIN = 0.9


def reach(rw, rw2, s2, l):
    """how far the compiled network edit moves MLP-l's output toward the edited program's, on X positions whose program
    output changed: median of <d_net, d_prog> / |d_prog|^2 (1 = edit fully realised at the component)"""
    _, rp = run(X, rw); _, rp2 = run(X, rw2); _, rn = run(X, NET); _, rn2 = run(X, NET, sd_=s2)
    dp = rp2["comps"][("mlp", l)] - rp["comps"][("mlp", l)]; dn = rn2["comps"][("mlp", l)] - rn["comps"][("mlp", l)]
    nn = dp.pow(2).sum(-1); m = nn > 1e-6 * nn.max().clamp(min=1e-12)
    if not m.any():
        return float("nan")
    return ((dn * dp).sum(-1)[m] / nn[m]).median().item()


def gate(res):
    """res: list of (agree, n_changed, reach). Score only realised edits; unrealised = compiler limit, reported apart."""
    real = [(ag, n) for ag, n, rc in res if rc >= REACH_MIN]
    out = dict(edits_with_effect=len(res), realised=len(real), unrealised=len(res) - len(real),
               median_reach=round(sorted(rc for _, _, rc in res)[len(res) // 2], 3))
    if real:
        out.update(passing=sum(ag / n >= TOL for ag, n in real), pooled=round(sum(ag for ag, _ in real) / sum(n for _, n in real), 4))
    out["pooled_all"] = round(sum(ag for ag, _, _ in res) / sum(n for _, n, _ in res), 4)
    return out


def table_edit_suite(rw, l):
    """row := other row for every pair; network side: min-norm W_out change mapping mean hidden per key to new rows"""
    tab = rw["mlp"][l]
    if not tab["vars"]:
        return None
    pairs = [(r1, r2) for r1 in range(len(tab["keys"])) for r2 in range(len(tab["keys"])) if r1 != r2]
    if len(pairs) > 200:
        pairs = [pairs[j_] for j_ in torch.randperm(len(pairs), generator=torch.Generator().manual_seed(1))[:200].tolist()]
    _, rn = run(ALL, NET); _, rt = run(ALL, rw)
    key_n = encode([rn["var"][n_] for n_ in tab["vars"]]).reshape(-1)
    hid = rn[("hid", l)].reshape(len(key_n), -1)
    i = torch.searchsorted(tab["keys"], key_n).clamp(max=len(tab["keys"]) - 1); ok = tab["keys"][i] == key_n
    Hm = torch.zeros(len(tab["keys"]), hid.shape[-1]).index_add_(0, i[ok], hid[ok]) / torch.bincount(i[ok], minlength=len(tab["keys"])).float().clamp(min=1)[:, None]
    Hp = torch.linalg.pinv(Hm); p = f"blocks.{l}."
    base_t = run(X, rw)[0]; res = []
    for r1, r2 in pairs:
            rows = tab["rows"].clone(); rows[r1] = tab["rows"][r2]
            rw2 = dict(att=rw["att"], mlp=dict(rw["mlp"]), head=rw.get("head", {})); rw2["mlp"][l] = dict(tab, rows=rows)
            R = rows - (Hm @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]); s2 = dict(sd); s2[p + "mlp.W_out"] = sd[p + "mlp.W_out"] + Hp @ R
            prog = run(X, rw2)[0]; net = run(X, NET, sd_=s2)[0]; ch = prog != base_t
            if ch.any():
                res.append(((net == prog)[ch].float().sum().item(), ch.sum().item(), reach(rw, rw2, s2, l)))
    if not res:
        return dict(edits_with_effect=0)
    return dict(gate(res), mapping="min-norm W_out")


def table_edit_suite_opt(rw, l, n_edits=40, steps=300):
    """edit = table row r1 := row r2 (slopes kept). Network side: optimise ALL of MLP-l's weights so that on clean inputs
    its output matches the edited program's MLP-l output (target uses only the program); compare answers on X."""
    tab = rw["mlp"][l]
    K = len(tab["keys"]); pairs = [(r1, r2) for r1 in range(K) for r2 in range(K) if r1 != r2]
    pairs = [pairs[j_] for j_ in torch.randperm(len(pairs), generator=torch.Generator().manual_seed(1))[:n_edits].tolist()]
    p = f"blocks.{l}."; base_t = run(X, rw)[0]; fit_tk = ALL[torch.randperm(ALL.shape[0], generator=torch.Generator().manual_seed(2))[:4000]]
    res = []
    for r1, r2 in pairs:
        rows = tab["rows"].clone(); rows[r1] = tab["rows"][r2]
        rw2 = dict(att=rw["att"], mlp=dict(rw["mlp"]), head=rw.get("head", {})); rw2["mlp"][l] = dict(tab, rows=rows)
        prog = run(X, rw2)[0]; ch = prog != base_t
        if not ch.any():
            continue
        _, rf = run(fit_tk, rw2); xin = rf[("xin", l)]; tgt = rf["comps"][("mlp", l)]
        ws = {n_: sd[p + n_].clone().requires_grad_(True) for n_ in ("mlp.W_in", "mlp.b_in", "mlp.W_out", "mlp.b_out")}
        opt = torch.optim.Adam(list(ws.values()), lr=3e-3); scale = tgt.pow(2).mean()
        with torch.enable_grad():
            for _ in range(steps):
                out = M.act(xin @ ws["mlp.W_in"] + ws["mlp.b_in"]) @ ws["mlp.W_out"] + ws["mlp.b_out"]
                loss = (out - tgt).pow(2).mean() / scale; opt.zero_grad(); loss.backward(); opt.step()
        s2 = dict(sd); s2.update({p + n_: w.detach() for n_, w in ws.items()})
        net = run(X, NET, sd_=s2)[0]
        res.append(((net == prog)[ch].float().sum().item(), ch.sum().item(), reach(rw, rw2, s2, l)))
    if not res:
        return dict(edits_with_effect=0)
    return dict(gate(res), mapping="optimise MLP weights")


# ------------------------------------------------------------------------------------------------ multi-intervention suite
def multi_sets(seed=0, n_random=200):
    """Interventions applied TOGETHER. Atoms: swap / delete / gdelete of every component, value settings of layer-0
    heads, q / k source replacements. At most one atom per target (component output, or one head's q / k side).
    Size 1 = the single tests; size 2 = all pairs of swap / delete / gdelete atoms on distinct components;
    size k >= 3 = n_random random sets (targets drawn without replacement, one random atom each), k up to #targets."""
    g = torch.Generator().manual_seed(seed)
    atoms = {}
    for c in comps_all:
        atoms.setdefault(c, []).extend([("swap",) + c, ("delete",) + c, ("gdelete",) + c])
    for h in range(H):
        atoms[("head", 0, h)].extend([("value", 0, h, t) for t in TOKS])
    for iv in TESTS:
        if iv[0] == "qk":
            atoms.setdefault(("qk", iv[2], iv[3], iv[1]), []).append(iv)
    targets = list(atoms)
    sdg = [a_ for c in comps_all for a_ in atoms[c] if a_[0] in ("swap", "delete", "gdelete")]
    tgt_of = lambda a_: a_[1:] if a_[0] in ("swap", "delete", "gdelete") else (("head", 0, a_[2]) if a_[0] == "value" else ("qk", a_[2], a_[3], a_[1]))
    out = {2: [[a1, a2] for i, a1 in enumerate(sdg) for a2 in sdg[i + 1:] if tgt_of(a1) != tgt_of(a2)]}
    for k in range(3, len(comps_all) + 1):
        sets = []
        for _ in range(n_random):
            ts = [targets[j] for j in torch.randperm(len(targets), generator=g)[:k].tolist()]
            sets.append([atoms[t][torch.randint(len(atoms[t]), (1,), generator=g).item()] for t in ts])
        out[k] = sets
    return out


def cp_lower(x, n, alpha=0.01):
    from scipy.stats import beta
    return 0.0 if x == 0 else float(beta.ppf(alpha, x, n - x + 1))


def multi_suite(ans_prog, ans_net, sets_by_k):
    """ans_prog / ans_net: callable(list of atoms) -> answers [N, T-1]. Per size k: mean / min per-position agreement,
    share of sets >= TOL with a 99% Clopper-Pearson lower bound, worst sets."""
    rep_ = {}
    for k, sets in sorted(sets_by_k.items()):
        ags, cls = [], []
        for st_ in sets:
            a_, r_ = ans_prog(st_), ans_net(st_)
            n_, mg_ = r_ if isinstance(r_, tuple) else (r_, None)
            ag = (a_ == n_).float().mean().item(); ags.append((ag, st_))
            if mg_ is not None:
                d_ = classify(a_, n_, mg_); cls.append((d_["tie_share"] >= a.frag_share, None if ag >= TOL else fail_class(d_)))
        x = sum(ag >= TOL for ag, _ in ags); n = len(ags)
        rep_[k] = dict(n=n, mean=round(sum(ag for ag, _ in ags) / n, 4), min=round(min(ag for ag, _ in ags), 4),
                       pass_share=round(x / n, 4), cp99_lower=round(cp_lower(x, n), 4),
                       worst=[(round(ag, 3), " + ".join(tname(a_) for a_ in st_)) for ag, st_ in sorted(ags, key=lambda z: z[0])[:5]])
        line = ""
        if cls:
            for lab, sel in (("robust", lambda c: not c[0]), ("fragile", lambda c: c[0])):
                sub = [(ag, c) for (ag, _), c in zip(ags, cls) if sel(c)]
                xs = sum(ag >= TOL for ag, _ in sub)
                rep_[k][lab] = dict(n=len(sub), passing=xs, cp99_lower=round(cp_lower(xs, len(sub)), 4) if sub else None)
            nst = sum(c[1] == "structural" for c in cls); npr = sum(c[1] == "precision" for c in cls)
            rep_[k]["fail_classes"] = dict(structural=nst, precision=npr)
            rep_[k]["no_structural_fail"] = dict(share=round((n - nst) / n, 4), cp99_lower=round(cp_lower(n - nst, n), 4))
            line = (f" | robust {rep_[k]['robust']['passing']}/{rep_[k]['robust']['n']} CP99 {rep_[k]['robust']['cp99_lower']}"
                    f" | fragile {rep_[k]['fragile']['passing']}/{rep_[k]['fragile']['n']} | fails: {nst} structural, {npr} precision")
        print(f"  multi k={k}: n={n} mean {rep_[k]['mean']} min {rep_[k]['min']} pass {x}/{n} CP99-lower {rep_[k]['cp99_lower']}{line}", flush=True)
    return rep_


def multi_for_twin(rw, n_in=1000, n_random=200):
    Xm, Dm = X[:n_in], DON[:n_in]
    mns, marg = means_for(rw); _, don = run(Dm, rw); _, ndon = run(Dm, NET)
    sets = multi_sets(0, n_random)
    single = {1: [[iv] for iv in TESTS if iv[0] != "clean"]}
    return multi_suite(lambda st_: run(Xm, rw, ("multi", st_), don, mns, marg)[0],
                       lambda st_: net_ans_margin(Xm, st_, ndon), {**single, **sets})


def replay(path):
    """rebuild the accepted rewrites of an admissible.json in order (forms: hard positional attention, head-output
    tables, MLP tables plain / + slope per var / + slope per row / soft)"""
    import re
    rw_ = dict(att={}, mlp={}, head={})
    for e_ in json.load(open(path))["summary"]["accepted"]:
        comp_, desc = e_["component"], e_["rewrite"]
        if comp_.endswith("attention"):
            l_, h_ = map(int, re.match(r"L(\d+)H(\d+)", comp_).groups())
            if desc.startswith("hard positional"):
                mode = json.loads(re.search(r"\[[^\]]*\]", desc).group(0)); P = torch.zeros(T, T); P[POS, torch.tensor(mode)] = 1
                rw_["att"][(l_, h_)] = P
            else:
                raise ValueError("replay: unsupported attention rewrite " + desc)
            continue
        vars_ = [v_.strip() for v_ in re.search(r"table\[([^\]]*)\]", desc).group(1).split(",")]
        vars_ = [] if vars_ == ["constant"] else vars_
        if comp_.endswith("output"):
            l_, h_ = map(int, re.match(r"L(\d+)H(\d+)", comp_).groups()); rw_["head"][(l_, h_)] = build_head_table(rw_, l_, h_, vars_)
            continue
        l_ = int(comp_[3:])
        if "soft" in desc:
            sv = re.search(r"soft (\w+)", desc).group(1); tab_ = build_soft_table(rw_, l_, vars_, sv)
            if "slope" in desc:
                tab_ = add_taylor(rw_, l_, tab_, None)
        else:
            tab_ = build_table(rw_, l_, vars_)
            m_ = re.search(r"slope per (\w+)", desc)
            if m_:
                tab_ = add_taylor(rw_, l_, tab_, None if m_.group(1) == "row" else m_.group(1))
        rw_["mlp"][l_] = tab_
    return rw_


if a.replay:
    rw = replay(a.replay); res_ = evaluate(rw)
    print("REPLAY", a.replay, "single tests passing", sum(v_[0] >= TOL for v_ in res_.values()), "/", len(res_),
          "failing", fails_of(res_), flush=True)
    mres = multi_for_twin(rw, a.n_multi_in, a.n_random)
    out = ROOT / "runs/M7" / (a.model + a.tag); out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(replay=a.replay, single={k_: list(v_) for k_, v_ in res_.items()}, failing=fails_of(res_), fragility=FRAG, multi=mres), open(out / "multi.json", "w"), indent=1, default=str)
    sys.exit(0)


# ------------------------------------------------------------------------------------------------ greedy construction
if __name__ != "__main__":
    raise ImportError("m7 imported as a library: stop before the greedy construction")
rw = dict(att={}, mlp={}, head={}); log = []
base_res = evaluate(rw); assert passes(base_res), "network vs itself must pass everything"
for l in range(L):
    for h in range(H):
        for desc, P in att_candidates(l, h, rw):
            rw2 = dict(att=dict(rw["att"]), mlp=dict(rw["mlp"]), head=dict(rw["head"])); rw2["att"][(l, h)] = P
            ca = clean_agree(rw2); entry = dict(component=f"L{l}H{h} attention", rewrite=desc, clean=[round(ca[0], 5), round(ca[1], 5)])
            if ca[0] < 0.999:
                entry["verdict"] = "rejected: not lossless"
            else:
                res = evaluate(rw2); fails = fails_of(res)
                entry["failing"] = fails
                entry["verdict"] = "ACCEPTED" if not fails else verdict_of(fails)
                if not fails:
                    rw = rw2
            log.append(entry); print(entry["component"], "|", entry["rewrite"][:60], "|", entry["verdict"], "| clean", entry["clean"],
                                     "|", list(entry.get("failing", {}).items())[:4], flush=True)
            if entry["verdict"].startswith("ACCEPTED"):
                break
    if l >= 1 and a.head_tables:
        for h in range(H):
            if (l, h) in rw["att"]:
                continue
            tried_h = 0
            for nk, st in mlp_candidates(l, rw):
                if tried_h >= a.max_try:
                    break
                tab = build_head_table(rw, l, h, st)
                rw2 = dict(att=dict(rw["att"]), mlp=dict(rw["mlp"]), head=dict(rw["head"])); rw2["head"][(l, h)] = tab
                ca = clean_agree(rw2)
                if ca[0] < 0.999:
                    continue
                tried_h += 1
                res = evaluate(rw2); fails = fails_of(res)
                entry = dict(component=f"L{l}H{h} output", rewrite=f"table[{', '.join(st) or 'constant'}] ({nk} rows)",
                             clean=[round(ca[0], 5), round(ca[1], 5)], failing=fails,
                             verdict="ACCEPTED" if not fails else verdict_of(fails))
                log.append(entry); print(entry["component"], "|", entry["rewrite"], "|", entry["verdict"], "| clean", entry["clean"],
                                         "|", list(fails.items())[:4], flush=True)
                if not fails:
                    rw = rw2; break
    tried = 0
    for nk, st in mlp_candidates(l, rw):
        if tried >= a.max_try:
            break
        tab0 = build_table(rw, l, st)
        rw2 = dict(att=dict(rw["att"]), mlp=dict(rw["mlp"]), head=dict(rw["head"])); rw2["mlp"][l] = tab0
        ca = clean_agree(rw2)
        if ca[0] < 0.999:
            continue
        tried += 1
        forms = [("plain", None)] + ([(f"+ slope per {v_}", v_) for v_ in st] + [("+ slope per row", "ROW")] if st else [])
        if a.soft and l == 0:
            forms += [(f"soft {v_}", ("SOFT", v_)) for v_ in st if v_.startswith("ptr")]
            forms += [(f"soft {v_} + slope per row", ("SOFTSLOPE", v_)) for v_ in st if v_.startswith("ptr")]
        accepted = False
        for fname, sb in forms:
            if isinstance(sb, tuple):
                tab = build_soft_table(rw, l, st, sb[1])
                if sb[0] == "SOFTSLOPE":
                    tab = add_taylor(rw, l, tab, None)
            else:
                tab = tab0 if fname == "plain" else add_taylor(rw, l, tab0, None if sb == "ROW" else sb)
            rw2 = dict(att=dict(rw["att"]), mlp=dict(rw["mlp"]), head=dict(rw["head"])); rw2["mlp"][l] = tab
            ca = clean_agree(rw2)
            entry = dict(component=f"MLP{l}", rewrite=f"table[{', '.join(st) or 'constant'}] ({nk} rows) {fname}", clean=[round(ca[0], 5), round(ca[1], 5)])
            if ca[0] < 0.999:
                entry["verdict"] = "rejected: not lossless"; entry["failing"] = {}
            else:
                res = evaluate(rw2); fails = fails_of(res)
                entry["failing"] = fails
                if not fails:
                    ed = table_edit_suite(rw2, l) if len(tab["keys"]) <= sd[f"blocks.{l}.mlp.W_in"].shape[1] // 2 else table_edit_suite_opt(rw2, l)
                    entry["edit_suite"] = ed
                    if ed and ed.get("realised", 0) and ed["pooled"] < TOL:
                        entry["verdict"] = "rejected: edit suite (realised edits disagree)"
                    else:
                        note = "" if not ed or ed.get("realised", 0) else " (edit check inconclusive: no edit realised by the compiler)"
                        entry["verdict"] = "ACCEPTED" + note; rw = rw2; accepted = True
                else:
                    entry["verdict"] = verdict_of(fails)
            log.append(entry); print(entry["component"], "|", entry["rewrite"], "|", entry["verdict"], "| clean", entry["clean"],
                                     "|", list(entry["failing"].items())[:4], entry.get("edit_suite", ""), flush=True)
            if accepted:
                break
        if accepted:
            break

final = evaluate(rw)
summary = dict(model=a.model, n_tests=len(TESTS), accepted=[e_ for e_ in log if e_["verdict"].startswith("ACCEPTED")],
               final_passing=sum(v_[0] >= TOL for v_ in final.values()), final_min=round(min(v_[0] for v_ in final.values()), 4),
               final_seq_min=round(min(v_[1] for v_ in final.values()), 4), seconds=round(time.perf_counter() - t0))
if a.multi:
    summary["multi"] = multi_for_twin(rw, a.n_multi_in, a.n_random)
print("SUMMARY", json.dumps({k_: v_ for k_, v_ in summary.items() if k_ not in ("accepted", "multi")}), flush=True)
for e_ in summary["accepted"]:
    print("  ACCEPTED", e_["component"], e_["rewrite"], e_.get("edit_suite", ""), flush=True)
out = ROOT / "runs/M7" / (a.model + a.tag); out.mkdir(parents=True, exist_ok=True)
summary["final_failing"] = fails_of(final)
json.dump(dict(summary=summary, log=log, fragility=FRAG, final={k_: [round(v_[0], 4), round(v_[1], 4)] for k_, v_ in final.items()}),
          open(out / "admissible.json", "w"), indent=1, default=str)
