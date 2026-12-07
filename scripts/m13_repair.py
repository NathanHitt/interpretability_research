"""M13: localise, diagnose and repair STRUCTURAL failures of an M7 twin (experiment_log M13).
1 collect   singles (all tests) + all swap/delete/gdelete pairs; keep failures labelled structural (m7.fail_class).
2 localise  revert one accepted rewrite at a time (exact network component back), rescore only the failing sets.
            culprit = the rewrite whose reversion restores the set (>= TOL); none alone -> try pairs ("coupled").
3 diagnose  per culprit and failing set, on the twin's own run under that set:
            off-range      the culprit's input lies far from every clean input (NN distance / clean NN distance)
            missing input  the culprit's error (true function - rewrite) is explained by a variable not in its key
            attention moves the network's attention under the set leaves the rewrite's fixed pattern
            linearisation  the rewrite with its slope term is worse than without (slope overshoots)
4 repair    candidates by diagnosis (interpolated count read, plain table, slope variants, key + missing variable,
            revert = keep the exact component). Accept the most readable candidate that keeps every single test
            passing, does not lower the pair pass count, and fixes at least one target failure. Repeat.
Acceptance bar unchanged (all singles >= TOL; pairs reported with CP99). Precision failures are left alone.
usage: python scripts/m13_repair.py <model> <admissible.json> [--n_in 500] [--rounds 3] [--tag ""]"""
import argparse, copy, importlib.util, json, re, sys, time
from pathlib import Path
import torch

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("admissible")
ap.add_argument("--n_in", type=int, default=500); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--tag", default="")
ap.add_argument("--far", type=float, default=3.0); ap.add_argument("--explained", type=float, default=0.5)
A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["m7", A.model, "--n", "1000"]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py"); m7 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m7)
except ImportError:
    pass
t0 = time.perf_counter(); sd, M, T, TOL = m7.sd, m7.M, m7.T, m7.TOL
Xm, Dm = m7.X[:A.n_in], m7.DON[:A.n_in]
_, NDON = m7.run(Dm, m7.NET)
PAIRS = m7.multi_sets(0, 1)[2]
SINGLES = [[iv] for iv in m7.TESTS if iv[0] != "clean"]
NETC = {}
log = []


def say(*x):
    print(*x, flush=True); log.append(" ".join(map(str, x)))


def net(st):
    k = tuple(m7.tname(a) for a in st)
    if k not in NETC:
        NETC[k] = m7.net_ans_margin(Xm, st, NDON)
    return NETC[k]


# ------------------------------------------------------------------------------------------------ rewrite items
def items_of(path):
    """accepted rewrites as (kind, key, desc) in acceptance order"""
    out = []
    for e in json.load(open(path))["summary"]["accepted"]:
        c, d = e["component"], e["rewrite"]
        if c.endswith("attention"):
            out.append(("att", tuple(map(int, re.match(r"L(\d+)H(\d+)", c).groups())), d))
        elif c.endswith("output"):
            out.append(("head", tuple(map(int, re.match(r"L(\d+)H(\d+)", c).groups())), d))
        else:
            out.append(("mlp", int(c[3:]), d))
    return out


def vars_of(desc):
    v = [x.strip() for x in re.search(r"table\[([^\]]*)\]", desc).group(1).split(",")]
    return [] if v == ["constant"] else v


def build(items):
    """twin from items, in order (same builders as m7.replay; extra forms: 'interp <cnt var>', 'no slope')"""
    rw = dict(att={}, mlp={}, head={})
    for kind, key, d in items:
        if kind == "att":
            mode = json.loads(re.search(r"\[[^\]]*\]", d).group(0)); P = torch.zeros(T, T); P[m7.POS, torch.tensor(mode)] = 1
            rw["att"][key] = P; continue
        vs = vars_of(d)
        if kind == "head":
            rw["head"][key] = m7.build_head_table(rw, key[0], key[1], vs); continue
        l = key
        if "soft" in d:
            sv = re.search(r"soft (\w+)", d).group(1); tab = m7.build_soft_table(rw, l, vs, sv)
            if "slope" in d:
                tab = m7.add_taylor(rw, l, tab, None)
        else:
            tab = m7.build_table(rw, l, vs)
            ms = re.search(r"slope per (\w+)", d)
            if ms:
                tab = m7.add_taylor(rw, l, tab, None if ms.group(1) == "row" else ms.group(1))
        mi = re.search(r"interp (\w+)", d)
        if mi:
            tab = dict(tab, interp=mi.group(1))
        rw["mlp"][l] = tab
    return rw


def label(it):
    kind, key, d = it
    return (f"MLP{key}" if kind == "mlp" else f"L{key[0]}H{key[1]} {'attention' if kind == 'att' else 'output'}") + " = " + d[:70]


# ------------------------------------------------------------------------------------------------ scoring
def score(rw, sets):
    """per set: (agreement, class) on Xm"""
    mns, marg = m7.means_for(rw); _, don = m7.run(Dm, rw); out = []
    for st in sets:
        a_ = m7.run(Xm, rw, ("multi", st), don, mns, marg)[0]; n_, mg = net(st)
        ag = (a_ == n_).float().mean().item()
        out.append((ag, None if ag >= TOL else m7.fail_class(m7.classify(a_, n_, mg))))
    return out


def full(rw):
    res = m7.evaluate(rw); fs = m7.fails_of(res)
    pr = score(rw, PAIRS)
    xp = sum(ag >= TOL for ag, _ in pr)
    return dict(single_pass=len(res) - len(fs), single_fail=fs, pair_pass=xp, pair_n=len(pr),
                pair_cp99=round(m7.cp_lower(xp, len(pr)), 4),
                pair_struct=[" + ".join(map(m7.tname, PAIRS[i])) for i, (ag, c) in enumerate(pr) if c == "structural"],
                pair_prec=sum(c == "precision" for _, c in pr), pr=pr)


def struct_sets(rep):
    s = [[iv for iv in m7.TESTS if m7.tname(iv) == k][0:1] for k, v in rep["single_fail"].items() if v[2] == "structural"]
    p = [PAIRS[i] for i, (ag, c) in enumerate(rep["pr"]) if c == "structural"]
    return [x for x in s if x] + p


# ------------------------------------------------------------------------------------------------ diagnosis
_, RCLEAN = m7.run(m7.ALL[:3000], m7.NET)


def nn_ratio(x, xc):
    """median over rows of (distance to nearest clean input) / (typical clean-to-clean NN distance)"""
    xf, cf = x.reshape(-1, x.shape[-1]), xc.reshape(-1, xc.shape[-1])
    cf = cf[torch.randperm(len(cf), generator=torch.Generator().manual_seed(0))[:4000]]
    d_iv = torch.cdist(xf[:2000], cf).min(1).values
    dcc = torch.cdist(cf[:1000], cf[1000:]).min(1).values
    return (d_iv.median() / dcc.median().clamp(min=1e-6)).item()


def diagnose(rw, it, st):
    kind, key, d = it
    mns, marg = m7.means_for(rw); _, don = m7.run(Dm, rw)
    _, rec = m7.run(Xm, rw, ("multi", st), don, mns, marg)
    if kind == "att":
        _, rn = m7.run(Xm, m7.NET, ("multi", st), NDON, m7.net_means, m7.net_marg)
        l, h = key; mode = json.loads(re.search(r"\[[^\]]*\]", d).group(0))
        mass = rn["A"][l][:, h][:, m7.POS, torch.tensor(mode)].mean().item()
        massc = RCLEAN["A"][l][:, h][:, m7.POS, torch.tensor(mode)].mean().item()
        return dict(kind="attention moves" if mass < massc - 0.1 else "attention ok", rule_mass=round(mass, 3), clean_mass=round(massc, 3))
    if kind == "head":
        l, h = key; x = rec[("xin", l)] if ("xin", l) in rec else None
        return dict(kind="head table (local test not implemented)")
    l = key; x = rec[("xin", l)]
    p = f"blocks.{l}."
    true = M.act(x @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]
    got = rec["comps"][("mlp", l)]
    # error of the rewrite on its own input under this set vs on clean inputs
    err = (got - true).pow(2).sum(-1)
    tab = rw["mlp"][l]
    _, rc = m7.run(m7.ALL[:2000], rw)
    xc = rc[("xin", l)]
    truec = M.act(xc @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]
    errc = (rc["comps"][("mlp", l)] - truec).pow(2).sum(-1)
    out = dict(err_ratio=round((err.mean() / errc.mean().clamp(min=1e-9)).item(), 2), nn_ratio=round(nn_ratio(x, xc), 2))
    # missing input: share of the residual explained by grouping on (key, v) beyond key alone
    res_ = (true - got).reshape(-1, true.shape[-1]); tot = (res_ - res_.mean(0)).pow(2).sum().item()
    key_vars = vars_of(d); expl = {}
    kv = m7.encode([rec["var"][v] for v in key_vars]).reshape(-1) if key_vars else torch.zeros(res_.shape[0], dtype=torch.long)

    def within(gk):
        u, inv = gk.unique(return_inverse=True)
        mu = torch.zeros(len(u), res_.shape[1]).index_add_(0, inv, res_) / torch.bincount(inv).float()[:, None]
        return (res_ - mu[inv]).pow(2).sum().item()
    base = within(kv)
    for v, val in rec["var"].items():
        if v in key_vars or not torch.is_tensor(val) or val.dim() != 2 or val.dtype.is_floating_point:
            continue
        gk = kv * 1000 + val.reshape(-1).clamp(0, 999)
        expl[v] = round(1 - within(gk) / max(base, 1e-9), 3)
    out["explained_by"] = dict(sorted(expl.items(), key=lambda z: -z[1])[:4])
    out["key_explains"] = round(1 - base / max(tot, 1e-9), 3)
    kinds = []
    if out["nn_ratio"] > A.far:
        kinds.append("off-range")
    if expl and max(expl.values()) >= A.explained and out["nn_ratio"] <= A.far:      # off-range errors masquerade as any variable
        kinds.append("missing input " + max(expl, key=expl.get))
    if "slope" in d:
        tab0 = m7.build_table(rw, l, key_vars); rw0 = dict(att=rw["att"], mlp=dict(rw["mlp"]), head=rw["head"]); rw0["mlp"][l] = tab0
        e0 = score(rw0, [st])[0][0]; e1 = score(rw, [st])[0][0]
        out["agree_without_slope"] = round(e0, 3); out["agree_with_slope"] = round(e1, 3)
        if e0 > e1 + 0.05:
            kinds.append("linearisation")
    out["kind"] = ", ".join(kinds) or "unexplained"
    return out


# ------------------------------------------------------------------------------------------------ repair candidates
def candidates(items, i, diag):
    kind, key, d = items[i]
    out = []
    if kind == "mlp":
        vs = vars_of(d)
        slope = re.search(r"slope per \w+", d)
        base = f"table[{', '.join(vs) or 'constant'}]"
        nrows = re.search(r"\((\d+) rows\)", d)
        for v in vs:
            if v.startswith("cnt"):
                out.append(d + f" interp {v}")
                out.append(f"{base} ({nrows.group(1) if nrows else '?'} rows) plain interp {v}")
        if slope:
            out.append(f"{base} ({nrows.group(1) if nrows else '?'} rows) plain")
            out += [f"{base} (rows) + slope per {v}" for v in vs if f"slope per {v}" not in d]
        for k_ in diag:
            m_ = re.search(r"missing input (\w+)", k_)
            if m_:
                v = m_.group(1); nb = f"table[{', '.join(vs + [v])}] (rows)"
                out += [nb + " plain", nb + " + slope per row"]
    elif kind == "head":
        for k_ in diag:
            m_ = re.search(r"missing input (\w+)", k_)
            if m_:
                out.append(f"table[{', '.join(vars_of(d) + [m_.group(1)])}] (rows)")
    seen = []
    return [(items[:i] + [(kind, key, c)] + items[i + 1:], c) for c in out if not (c in seen or seen.append(c))] + \
           [(items[:i] + items[i + 1:], "REVERT (exact component)")]


# ------------------------------------------------------------------------------------------------ main loop
items = items_of(A.admissible)
say("rewrites:", [label(it) for it in items])
rw = build(items); cur = full(rw)
start = {k: v for k, v in cur.items() if k != "pr"}
say(f"start: singles {cur['single_pass']}/{len(m7.TESTS)}, pairs {cur['pair_pass']}/{cur['pair_n']} CP99 {cur['pair_cp99']}, "
    f"structural pairs {len(cur['pair_struct'])}, precision pairs {cur['pair_prec']}, structural singles "
    f"{[k for k, v in cur['single_fail'].items() if v[2] == 'structural']}")
history = []
for rnd in range(A.rounds):
    targets = struct_sets(cur)
    if not targets:
        say("no structural failures left"); break
    # localise
    cul = {}
    for i, it in enumerate(items):
        sc = score(build(items[:i] + items[i + 1:]), targets)
        cul[i] = sc
    per_set = []
    for j, st in enumerate(targets):
        best = max(range(len(items)), key=lambda i: cul[i][j][0])
        per_set.append((best, cul[best][j][0] >= TOL))
    counts = {}
    for best, ok in per_set:
        counts[best] = counts.get(best, 0) + 1
    coupled = [targets[j] for j, (b, ok) in enumerate(per_set) if not ok]
    say(f"round {rnd}: {len(targets)} structural failing sets; culprit counts "
        f"{ {label(items[b]): c for b, c in counts.items()} }; not fixed by any single reversion: {len(coupled)}")
    if coupled and len(items) > 1:
        pairs_i = [(i, j) for i in range(len(items)) for j in range(i + 1, len(items))]
        fixed = {}
        for i, j in pairs_i:
            sc = score(build([it for k, it in enumerate(items) if k not in (i, j)]), coupled)
            fixed[(i, j)] = sum(a >= TOL for a, _ in sc)
        say("   coupled: sets fixed by reverting pairs of rewrites", {f"{label(items[i])} & {label(items[j])}": n for (i, j), n in fixed.items() if n})
    # diagnose the main culprit on up to 4 of its sets
    main = max(counts, key=counts.get)
    sets_main = [targets[j] for j, (b, ok) in enumerate(per_set) if b == main][:4]
    diags = []
    for st in sets_main:
        dg = diagnose(rw, items[main], st); diags.append(dg)
        say("   diagnose", label(items[main]), "|", " + ".join(map(m7.tname, st)), "|", json.dumps(dg))
    # repair
    cl = label(items[main]); tried = []
    for cand_items, cdesc in candidates(items, main, [dg["kind"] for dg in diags]):
        try:
            r2 = full(build(cand_items))
        except Exception as ex:                                     # a form that cannot be built here
            say("   candidate", cdesc, "| build failed:", repr(ex)[:120]); continue
        fixed_t = sum(a >= TOL for a, _ in score(build(cand_items), targets))
        ok = r2["single_pass"] >= cur["single_pass"] and r2["pair_pass"] >= cur["pair_pass"] and fixed_t > 0
        say(f"   candidate {cdesc[:80]} | singles {r2['single_pass']} pairs {r2['pair_pass']}/{r2['pair_n']} "
            f"structural pairs {len(r2['pair_struct'])} | targets fixed {fixed_t}/{len(targets)} | {'OK' if ok else 'no'}")
        tried.append((ok, cdesc.startswith("REVERT"), -r2["pair_pass"], len(r2["pair_struct"]), cdesc, cand_items, r2))
    good = sorted([t for t in tried if t[0]], key=lambda t: (t[1], t[2], t[3]))   # readable first, then most pairs
    if not good:
        say("   no candidate repairs this culprit; stop"); history.append(dict(round=rnd, culprit=cl, diagnosis=diags, repaired=None)); break
    _, _, _, _, cdesc, items, cur = good[0]
    rw = build(items)
    say(f"   APPLIED {cdesc} -> singles {cur['single_pass']}, pairs {cur['pair_pass']}/{cur['pair_n']} CP99 {cur['pair_cp99']}, structural pairs {len(cur['pair_struct'])}")
    history.append(dict(round=rnd, culprit=cl, diagnosis=diags, repaired=cdesc,
                        after={k: v for k, v in cur.items() if k != "pr"}))

out = ROOT / "runs/M13" / A.model; out.mkdir(parents=True, exist_ok=True)
final = {k: v for k, v in cur.items() if k != "pr"}
json.dump(dict(start=start, final=final, history=history, items=[list(map(str, it)) for it in items], log=log,
               summary=dict(accepted=[dict(component=(f"MLP{k}" if kd == "mlp" else f"L{k[0]}H{k[1]} {'attention' if kd == 'att' else 'output'}"),
                                           rewrite=d) for kd, k, d in items]),
               seconds=round(time.perf_counter() - t0)), open(out / f"repair{A.tag}.json", "w"), indent=1, default=str)
say("saved", out / f"repair{A.tag}.json", "seconds", round(time.perf_counter() - t0))
