"""M8: self-contained program under the M7 test suite (experiment_log M8).
The program runs ONLY its own paths (structure.json): every consumer (head q / k / v, MLP input, readout) sees the sum of
its listed paths plus ONE constant stand-in (global clean mean of everything it does not list). Nothing else of the
network is present. MLPs are either the network's MLP function of the program's input, or a rewrite (table on named
variables + Taylor slope at the per-key mean input). The 105 / 243 M7 tests are applied in program terms:
  swap head / mlp: paths through the component take the donor run's value; delete: the program's clean per-position mean;
  value 0 h c: the head's wte path := wb u(BOS) + (1-wb) u(c); qk side l h src: q / k paths that start at src := their
  clean global mean (nothing to do if the program does not list src there).
Answers are compared with the NETWORK's answers under the same test (from m7).
usage: python scripts/m8_selfcontained.py <model> <structure.json> [--mlp_table "0:pos,cnt0_2:cnt0_2"] [--add "mlp0:wpe"] [--tag x]"""
import argparse, copy, importlib.util, json, sys, time
from pathlib import Path
import torch

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("structure")
ap.add_argument("--mlp_table", action="append", default=[], help="l:var1,var2:slope_by ('' = plain, ROW = per row)")
ap.add_argument("--add", action="append", default=[], help="consumer:path, consumer = mlp<l> | lm_head | q<l>.<h> | k<l>.<h>")
ap.add_argument("--tag", default=""); ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--edits", default="", help="l:var = table-row edits at MLP-l between keys that differ only in var")
ap.add_argument("--n_edits", type=int, default=60)
ap.add_argument("--multi", type=int, default=0); ap.add_argument("--n_random", type=int, default=200); ap.add_argument("--n_multi_in", type=int, default=1000)
A_ = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from ibdecomp.path_relevance import PAT  # noqa: E402
sys.argv = ["m7", A_.model, "--n", str(A_.n)]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py"); m7 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m7)
except ImportError:
    pass
torch.set_grad_enabled(False); t0 = time.perf_counter()
sd, T, L, H, ALL, X, DON, TOKS, BOS, M = m7.sd, m7.T, m7.L, m7.H, m7.ALL, m7.X, m7.DON, m7.TOKS, m7.BOS, m7.M

# ------------------------------------------------------------------------------------------------ structure
st = json.load(open(A_.structure))["config"]
cfg = {}
for k_, v_ in st.items():
    if k_ == "lm_head":
        cfg["lm_head"] = list(dict.fromkeys(v_))                      # drop duplicated terms
    else:
        cfg[int(k_)] = {s: ({int(h): list(dict.fromkeys(p)) for h, p in v_[s].items()} if s != "mlp" else list(dict.fromkeys(v_[s])))
                        for s in ("q", "k", "v", "mlp")}
for ad in A_.add:
    con, p = ad.split(":")
    if con == "lm_head":
        lst = cfg["lm_head"]
    elif con.startswith("mlp"):
        lst = cfg[int(con[3:])]["mlp"]
    else:
        l_, h_ = map(int, con[1:].split(".")); lst = cfg[l_][con[0]][h_]
    if p not in lst:
        lst.append(p)
def derive(c):
    """value lists = tails of every used path through a head (as m2.consistent); returns the active heads"""
    for l in range(L):
        for h in range(H):
            c[l]["v"][h] = []
    todo = list(c["lm_head"]) + [p for l in range(L) for p in c[l]["mlp"]] + [p for l in range(L) for s in "qk" for ps in c[l][s].values() for p in ps]
    while todo:
        p = todo.pop(); nodes = PAT.findall(p)
        if len(nodes) < 2:
            continue
        _, l_, h_ = nodes[0].split("-"); tail = "-".join(nodes[1:])
        if tail not in c[int(l_)]["v"][int(h_)]:
            c[int(l_)]["v"][int(h_)].append(tail); todo.append(tail)
    return {(l, h) for l in range(L) for h in range(H) if c[l]["v"][h]}


active = derive(cfg)
src_name = lambda s: s if isinstance(s, str) else (f"attn_output-{s[1]}-{s[2]}" if s[0] == "head" else f"mlp-{s[1]}")


# ------------------------------------------------------------------------------------------------ path algebra
def comp(path, ctx, iv=None):
    """value of a path in context ctx; memoised per (path, interventions) inside ctx (shared sub-paths computed once)"""
    ivs = iv if isinstance(iv, list) else (list(iv[1]) if iv and iv[0] == "multi" else ([iv] if iv else []))
    if ctx["toks"].shape[0] > 5000:                                 # big contexts (all inputs): no cache, memory
        return _comp(path, ctx, ivs)
    key = (path, tuple(map(str, ivs))); cache = ctx.setdefault("_cache", {})
    if key not in cache:
        cache[key] = _comp(path, ctx, ivs)
    return cache[key]


def _comp(path, ctx, ivs):
    nodes = PAT.findall(path); first = nodes[0]
    if len(nodes) == 1:
        if first == "wte":
            return sd["embed.W_E"][ctx["toks"]]
        if first == "wpe":
            return sd["pos_embed.W_pos"][:T].expand(ctx["toks"].shape[0], -1, -1)
        return ctx["mlp"][int(first[4:])]
    _, l_, h_ = first.split("-"); l_, h_ = int(l_), int(h_); rest = "-".join(nodes[1:])
    for iv in ivs:
        if iv[0] == "swap" and iv[1] == "head" and (iv[2], iv[3]) == (l_, h_):
            return comp(path, ctx["donor"], None)
        if iv[0] in ("delete", "gdelete") and iv[1] == "head" and (iv[2], iv[3]) == (l_, h_):
            return (ctx["pm"][path] if iv[0] == "delete" else ctx["gpm"][path]).expand(ctx["toks"].shape[0], T, -1)
        if iv[0] == "value" and (iv[1], iv[2]) == (l_, h_) and rest == "wte":
            p = f"blocks.{l_}."; u = lambda t_: (sd["embed.W_E"][t_] @ sd[p + "attn.W_V"][h_]) @ sd[p + "attn.W_O"][h_]
            wb = ctx["A"][l_][:, h_, :, 0:1]; return wb * u(BOS) + (1 - wb) * u(iv[3])
    p = f"blocks.{l_}."
    return ctx["A"][l_][:, h_] @ (comp(rest, ctx, ivs) @ sd[p + "attn.W_V"][h_]) @ sd[p + "attn.W_O"][h_]


# network clean context: full consumer inputs and path components with the network's own attention / MLP outputs
_, rn = m7.run(ALL, m7.NET)
net_ctx = dict(toks=ALL, A=rn["A"], mlp={l: rn["comps"][("mlp", l)] for l in range(L)})
xpre = {0: rn["comps"]["wte"] + rn["comps"]["wpe"]}
for l in range(1, L):
    xpre[l] = rn[("xin", l - 1)] + rn["comps"][("mlp", l - 1)]
final = rn[("xin", L - 1)] + rn["comps"][("mlp", L - 1)]
gm = lambda z: z.mean((0, 1), keepdim=True)
NET_PATH = {}                                                       # network clean value of each path (cache)


def npath(p):
    if p not in NET_PATH:
        NET_PATH[p] = gm(comp(p, net_ctx))
    return NET_PATH[p]


def standins(c):
    """stand-in = global clean mean of (network consumer input - listed paths) = mean(input) - sum of path means"""
    S = {}
    for l in range(L):
        for h in range(H):
            for s in "qk":
                S[(s, l, h)] = gm(xpre[l]) - sum((npath(p) for p in c[l][s][h]), torch.zeros(1))
        S[("mlp", l)] = gm(rn[("xin", l)]) - sum((npath(p) for p in c[l]["mlp"]), torch.zeros(1))
    S[("lm_head",)] = gm(final) - sum((npath(p) for p in c["lm_head"]), torch.zeros(1))
    return S


STAND = standins(cfg)
MLP_CONST = {l: gm(rn["comps"][("mlp", l)]) for l in range(L)}


def mlp_fn(l, z):
    p = f"blocks.{l}."
    return M.act(z @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]


def prun(tk, tabs, iv=None, donor=None, pm=None, gmn=None, marg=None):
    """program forward. tabs = {l: table dict (m7 format)}. Returns answers, ctx (A, mlp, var, xin, paths)."""
    B = tk.shape[0]
    ivs = list(iv[1]) if iv and iv[0] == "multi" else ([iv] if iv else [])
    ctx = dict(toks=tk, A={}, mlp={}, donor=donor, pm=pm, gpm=gmn, xin={}); var = {"tok": tk, "pos": m7.POS.expand(B, T)}; marg_set = set()
    ctx["var"] = var
    for l in range(L):
        A_l = torch.zeros(B, H, T, T)
        for h in range(H):
            if (l, h) not in active:
                continue
            ins = {}
            for s in "qk":
                z = STAND[(s, l, h)]
                for p in cfg[l][s][h]:
                    if any(v_[0] == "qk" and (v_[1], v_[2], v_[3]) == (s, l, h) and PAT.findall(p)[0] == src_name(v_[4]) for v_ in ivs):
                        z = z + gmn[p]
                    else:
                        z = z + comp(p, ctx, ivs)
                ins[s] = z
            pf = f"blocks.{l}."
            q = ins["q"] @ sd[pf + "attn.W_Q"][h] + sd[pf + "attn.b_Q"][h]; k = ins["k"] @ sd[pf + "attn.W_K"][h] + sd[pf + "attn.b_K"][h]
            S = (q @ k.transpose(-1, -2)) / (m7.cfg["d_head"] ** 0.5)
            A_l[:, h] = S.masked_fill(~m7.MASK, float("-inf")).softmax(-1)
        ctx["A"][l] = A_l
        if l == 0:                                                 # named layer-0 variables, as in m7
            for h in range(H):
                A = A_l[:, h]
                var[f"ptr{h}"] = tk.gather(1, A.argmax(-1))
                w = A[:, :, 1:] / A[:, :, 1:].sum(-1, keepdim=True).clamp(min=1e-9)
                for t in TOKS:
                    cf = (w * (tk[:, None, 1:] == t).float()).sum(-1).mul(T - 1); var[f"cntf{h}_{t}"] = cf; var[f"cnt{h}_{t}"] = cf.round().long()
            for iv in ivs:
                if iv[0] == "value":
                    h, cc = iv[2], iv[3]; var[f"ptr{h}"] = torch.full_like(tk, cc)
                    for t in TOKS:
                        var[f"cnt{h}_{t}"] = torch.full_like(tk, (T - 1) if t == cc else 0); var[f"cntf{h}_{t}"] = var[f"cnt{h}_{t}"].float()
                if iv[0] in ("swap", "delete", "gdelete") and iv[1] == "head" and iv[2] == 0:
                    h = iv[3]; names = [f"ptr{h}"] + [f"cnt{h}_{t}" for t in TOKS] + [f"cntf{h}_{t}" for t in TOKS]
                    if iv[0] == "swap":
                        for nm in names:
                            var[nm] = donor["var"][nm]
                    else:
                        marg_set |= set(names)
        hit = [v_ for v_ in ivs if v_[0] in ("swap", "delete", "gdelete") and v_[1] == "mlp" and v_[2] == l]
        if hit:
            iv_ = hit[0]
            ctx["mlp"][l] = donor["mlp"][l] if iv_[0] == "swap" else (pm if iv_[0] == "delete" else gmn)[f"mlp-{l}"].expand(B, T, -1)
            continue
        if cfg[l]["mlp"]:
            z = STAND[("mlp", l)] + sum((comp(p, ctx, ivs) for p in cfg[l]["mlp"]), torch.zeros(1)); ctx["xin"][l] = z
            ctx["mlp"][l] = (tabs[l](z) if callable(tabs[l]) else m7.lookup(tabs[l], var, marg_set, marg, B, z, None)) if l in tabs else mlp_fn(l, z)
        else:
            ctx["mlp"][l] = MLP_CONST[l].expand(B, T, -1)
    fin = STAND[("lm_head",)] + sum((comp(p, ctx, ivs) for p in cfg["lm_head"]), torch.zeros(1))
    return (fin @ sd["unembed.W_U"] + sd["unembed.b_U"])[:, 1:].argmax(-1), ctx


def paths_of(c, act):
    return sorted({p for l in range(L) for s in "qk" for h in range(H) for p in c[l][s][h]} | set(c["lm_head"])
                  | {p for l in range(L) for p in c[l]["mlp"]}
                  | {f"attn_output-{l}-{h}-{t}" for (l, h) in act for t in c[l]["v"][h]})


all_paths = paths_of(cfg, active)


def set_structure(c):
    """switch the program to structure c (same format as cfg); used by the pruner (m14_prune.py)"""
    global cfg, active, STAND, all_paths
    cfg = c; active = derive(cfg); STAND = standins(cfg); all_paths = paths_of(cfg, active)


def stats(tabs):
    _, c = prun(ALL[:5000], tabs)
    pm = {p: comp(p, c).mean(0, keepdim=True) for p in all_paths}
    pm.update({f"mlp-{l}": c["mlp"][l].mean(0, keepdim=True) for l in range(L)})
    gmn = {p: gm(comp(p, c)) for p in all_paths}
    gmn.update({f"mlp-{l}": gm(c["mlp"][l]) for l in range(L)})
    c.pop("_cache", None)
    marg = {}
    for nm, v_ in c["var"].items():
        if nm in ("tok", "pos"):
            continue
        vals, cnt = v_.reshape(-1).unique(return_counts=True); marg[nm] = (vals.tolist(), (cnt.float() / cnt.sum()).tolist())
    return pm, gmn, marg


def build_tab(tabs, l, names, slope_by):
    """rows = mean program MLP-l output per key (program clean run, all inputs); slope = network MLP Jacobian at the
    per-key mean PROGRAM input (shared over keys with the same value of slope_by; 'ROW' = per key; '' = none)"""
    _, c = prun(ALL, {k_: v_ for k_, v_ in tabs.items() if k_ != l})
    m = c["mlp"][l]; z = c["xin"][l]; d = m.shape[-1]
    key = m7.encode([c["var"][nm] for nm in names]).reshape(-1); u, inv = key.unique(return_inverse=True); K = len(u)
    cnt = torch.bincount(inv, minlength=K).float()[:, None]
    rows = torch.zeros(K, d).index_add_(0, inv, m.reshape(-1, d)) / cnt
    tab = dict(vars=list(names), keys=u, rows=rows, mean=m.reshape(-1, d).mean(0))
    if slope_by:
        dz = z.shape[-1]; xbar = torch.zeros(K, dz).index_add_(0, inv, z.reshape(-1, dz)) / cnt
        with torch.enable_grad():
            J = torch.stack([torch.autograd.functional.jacobian(lambda y: mlp_fn(l, y), xbar[k_]).T for k_ in range(K)])
        if slope_by != "ROW":
            j = names.index(slope_by); grp = (u // 100 ** (len(names) - 1 - j)) % 100
            for g in grp.unique():
                J[grp == g] = J[grp == g].mean(0)
        tab["taylor"] = (xbar, J, "all")
    return tab


if __name__ != "__main__":
    raise ImportError("m8 imported as a library: stop before the CLI evaluation")
tabs = {}
for spec_ in A_.mlp_table:
    l_, names, sb = spec_.split(":"); tabs[int(l_)] = build_tab(tabs, int(l_), names.split(","), sb)

# ------------------------------------------------------------------------------------------------ evaluate
pm, gmn, marg = stats(tabs)
_, dctx = prun(DON, tabs)
ans_clean, _ = prun(ALL, tabs); net_clean, _ = m7.run(ALL, m7.NET)
clean = ((ans_clean == net_clean).float().mean().item(), (ans_clean == net_clean).all(1).float().mean().item())
res = {}
for iv in m7.TESTS:
    a_ = prun(X, tabs, None if iv[0] == "clean" else iv, dctx, pm, gmn, marg)[0]; n_ = m7.NET_ANS[m7.tname(iv)]
    res[m7.tname(iv)] = [round((a_ == n_).float().mean().item(), 4), round((a_ == n_).all(1).float().mean().item(), 4)]
    m7.DIAG[m7.tname(iv)] = m7.classify(a_, n_, m7.NET_MARGIN[m7.tname(iv)])
fails = m7.fails_of(res)
import os
if os.environ.get("DIAG"):
    for iv in m7.TESTS:
        if m7.tname(iv) in fails:
            a_, c_ = prun(X, tabs, iv, dctx, pm, gmn, marg); n_ = m7.NET_ANS[m7.tname(iv)]
            _, rnet = m7.run(X, m7.NET, iv, *(lambda mm: (m7.run(DON, m7.NET)[1], mm[0], mm[1]))(m7.means_for(m7.NET)))
            print("DIAG", m7.tname(iv), "prog", torch.bincount(a_.flatten(), minlength=10).tolist(), "net", torch.bincount(n_.flatten(), minlength=10).tolist(), flush=True)
            for h in range(H):
                if (1, h) in active:
                    print("   L1H%d BOS mass prog %.3f net %.3f" % (h, c_["A"][1][:, h, 1:, 0].mean(), rnet["A"][1][:, h, 1:, 0].mean()), flush=True)
    _, c_ = prun(X, tabs); _, rnet = m7.run(X, m7.NET)
    for h in range(H):
        if (1, h) in active:
            print("clean L1H%d BOS mass prog %.3f net %.3f" % (h, c_["A"][1][:, h, 1:, 0].mean(), rnet["A"][1][:, h, 1:, 0].mean()), flush=True)
groups = {}
for k_, v_ in res.items():
    g = k_.split()[0]; groups.setdefault(g, []).append(v_[0])
summ = dict(model=A_.model, structure=A_.structure, tables=A_.mlp_table, added=A_.add, clean=[round(clean[0], 5), round(clean[1], 5)],
            passing=len(res) - len(fails), n_tests=len(res), min=min(v_[0] for v_ in res.values()),
            by_type={g: dict(n=len(v_), passing=sum(x_ >= m7.TOL for x_ in v_), min=min(v_)) for g, v_ in groups.items()},
            failing=fails, fragile_tests=[k_ for k_, v_ in m7.FRAG.items() if v_["fragile"]], seconds=round(time.perf_counter() - t0))
if A_.edits:
    summ["edit_suite"] = None  # filled below
print(json.dumps(summ, indent=1), flush=True)
out = ROOT / "runs/M8" / A_.model; out.mkdir(parents=True, exist_ok=True)
json.dump(dict(summ, tests=res, config={str(k_): v_ for k_, v_ in cfg.items()}), open(out / f"selfcontained{A_.tag}.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------------ edit suite (M8-E)
def edit_suite(l, evar):
    """Program edit: row k := row k' (value AND slope; x̄_k kept), k, k' differ only in `evar`.
    Network counterpart (activation intervention, no weights changed): at positions whose NETWORK key is k, MLP-l runs on
    its input shifted by x̄net_k' - x̄net_k (network per-key mean inputs). Score: agreement on the positions whose program
    answer changes, plus overall agreement."""
    tab = tabs[l]; names = tab["vars"]; j = names.index(evar); div = 100 ** (len(names) - 1 - j)
    keys = tab["keys"]; K = len(keys)
    rest = keys - ((keys // div) % 100) * div
    pairs = [(a, b) for a in range(K) for b in range(K) if a != b and rest[a] == rest[b]]
    pairs = [pairs[i_] for i_ in torch.randperm(len(pairs), generator=torch.Generator().manual_seed(1))[:A_.n_edits].tolist()]
    _, rn_ = m7.run(ALL, m7.NET); kn = m7.encode([rn_["var"][nm] for nm in names]).reshape(-1); xn = rn_[("xin", l)].reshape(len(kn), -1)
    uk, inv = kn.unique(return_inverse=True)
    xbar_net = {int(u_): xn[inv == i_].mean(0) for i_, u_ in enumerate(uk)}
    base_p = prun(X, tabs)[0]; base_n = m7.NET_ANS["clean"]; out = []
    for a, b in pairs:
        ka, kb = int(keys[a]), int(keys[b])
        if ka not in xbar_net or kb not in xbar_net:
            continue
        t2 = dict(tab, rows=tab["rows"].clone()); t2["rows"][a] = tab["rows"][b]
        if tab.get("taylor") is not None:
            xb, J, part = tab["taylor"]; J2 = J.clone(); J2[a] = J[b]; t2["taylor"] = (xb, J2, part)
        tabs2 = dict(tabs); tabs2[l] = t2
        prog = prun(X, tabs2)[0]
        shift = xbar_net[kb] - xbar_net[ka]
        def fn(m, xm, var, ka=ka, shift=shift):
            hit = (m7.encode([var[nm] for nm in names]) == ka)[..., None]
            return torch.where(hit, mlp_fn(l, xm + shift), m)
        net = m7.run(X, m7.NET, ("edit_mlp", l, fn))[0]
        ch = prog != base_p; chn = net != base_n
        out.append(dict(edit=f"{names}: {ka} := {kb}", changed_prog=int(ch.sum()), changed_net=int(chn.sum()),
                        agree_changed=round((net == prog)[ch].float().mean().item(), 4) if ch.any() else None,
                        agree_all=round((net == prog).float().mean().item(), 4)))
    eff = [e for e in out if e["changed_prog"] > 0]
    tot = sum(e["changed_prog"] for e in eff)
    return dict(n_edits=len(out), with_effect=len(eff), passing=sum(e["agree_changed"] >= m7.TOL for e in eff),
                pooled_changed=round(sum(e["agree_changed"] * e["changed_prog"] for e in eff) / max(tot, 1), 4),
                min_all=min(e["agree_all"] for e in out) if out else None, edits=out)


if A_.edits:
    l_, ev = A_.edits.split(":"); summ["edit_suite"] = edit_suite(int(l_), ev)
    print(json.dumps({k_: v_ for k_, v_ in summ["edit_suite"].items() if k_ != "edits"}), flush=True)
    for e in summ["edit_suite"]["edits"]:
        if e["changed_prog"] and e["agree_changed"] < m7.TOL:
            print("  FAIL", e, flush=True)
    json.dump(dict(summ, tests=res, config={str(k_): v_ for k_, v_ in cfg.items()}), open(out / f"selfcontained{A_.tag}.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------------ multi-intervention suite
if A_.multi:
    Xm, Dm = X[:A_.n_multi_in], DON[:A_.n_multi_in]
    _, dctx_m = prun(Dm, tabs); _, ndon = m7.run(Dm, m7.NET)
    sets = m7.multi_sets(0, A_.n_random); sets[1] = [[iv] for iv in m7.TESTS if iv[0] != "clean"]
    summ["multi"] = m7.multi_suite(lambda st_: prun(Xm, tabs, ("multi", st_), dctx_m, pm, gmn, marg)[0],
                                   lambda st_: m7.net_ans_margin(Xm, st_, ndon), sets)
    json.dump(dict(summ, tests=res, config={str(k_): v_ for k_, v_ in cfg.items()}), open(out / f"selfcontained{A_.tag}.json", "w"), indent=1, default=str)
