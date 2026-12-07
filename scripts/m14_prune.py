"""M14: prune the UNPRUNED self-contained program under the full intervention suite (experiment_log M14).
Start = every path (program == network). Remove parts greedily; a removed path's contribution joins its consumer's
constant stand-in. A removal is kept only if
  - clean agreement >= --clean_min, every single test >= TOL, and
  - pairs (all swap / delete / gdelete pairs, --n_pair inputs): failures <= the most that keeps CP99 >= --gate.
Order: whole components first (a head: every path through it + its q / k; an MLP: every path through it + its input),
then single (consumer, path) entries, least clean variance first. Repeats passes until nothing more can go.
usage: python scripts/m14_prune.py <model> [--n 1500] [--n_pair 500] [--gate 0.95] [--passes 2]"""
import argparse, copy, importlib.util, json, sys, time
from pathlib import Path
import torch

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--n", type=int, default=1500)
ap.add_argument("--n_pair", type=int, default=500); ap.add_argument("--gate", type=float, default=0.95)
ap.add_argument("--clean_min", type=float, default=0.99); ap.add_argument("--passes", type=int, default=2)
ap.add_argument("--start", default=""); ap.add_argument("--tag", default="")
ap.add_argument("--batch", type=int, default=0, help="batched removal with bisection: first chunk size (0 = one entry at a time)")
ap.add_argument("--n_screen", type=int, default=0, help="inputs for single tests during the search (0 = all --n)")
ap.add_argument("--pairs_screen", type=int, default=0, help="random pairs used during the search (0 = all); the final check is always full")
ap.add_argument("--skip_components", type=int, default=0)
A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
start = A.start or str(ROOT / "runs/M14" / A.model / "structure_full.json")
sys.argv = ["m8", A.model, start, "--n", str(A.n)]
spec = importlib.util.spec_from_file_location("m8", ROOT / "scripts" / "m8_selfcontained.py"); m8 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m8)
except ImportError:
    pass
m7 = m8.m7; L, H, TOL = m8.L, m8.H, m7.TOL; t0 = time.perf_counter()
OUT = ROOT / "runs/M14" / A.model; OUT.mkdir(parents=True, exist_ok=True)
X, DON = m8.X, m8.DON
Xm, Dm = X[:A.n_pair], DON[:A.n_pair]
PAIRS = m7.multi_sets(0, 1)[2]
_, NDON = m7.run(Dm, m7.NET)
NETP = [m7.net_ans_margin(Xm, st, NDON) for st in PAIRS]
MAXF = max(f for f in range(len(PAIRS) + 1) if m7.cp_lower(len(PAIRS) - f, len(PAIRS)) >= A.gate) if m7.cp_lower(len(PAIRS), len(PAIRS)) >= A.gate else 0
SINGLES = [iv for iv in m7.TESTS if iv[0] != "clean"]
log = []


def say(*x):
    print(*x, flush=True); log.append(" ".join(map(str, x)))


SCR_P = sorted(torch.randperm(len(PAIRS), generator=torch.Generator().manual_seed(3))[:A.pairs_screen].tolist()) if A.pairs_screen else None
MAXF_S = (max(f for f in range(len(SCR_P) + 1) if (len(SCR_P) - f) / len(SCR_P) >= 1 - MAXF / len(PAIRS)) if SCR_P else MAXF)
FAILING_FIRST = []                                                  # tests that failed recently are tried first (fast rejection)


def check(c, full_report=False):
    """returns (ok, report). Early exit on the first failure unless full_report. The search (not full_report) may use
    fewer inputs (--n_screen) and a pair sample (--pairs_screen)."""
    X = m8.X if (full_report or not A.n_screen) else m8.X[:A.n_screen]
    m8.set_structure(copy.deepcopy(c)); pm, gmn, marg = m8.stats({}); _, dctx = m8.prun(DON[:len(X)], {})
    ans = m8.prun(X, {})[0]; cl = (ans == m7.NET_ANS["clean"][:len(X)]).float().mean().item()
    rep = dict(clean=round(cl, 5), single_fail={}, pair_fail=0)
    if cl < A.clean_min and not full_report:
        return False, rep
    order = [iv for iv in SINGLES if m7.tname(iv) in FAILING_FIRST] + [iv for iv in SINGLES if m7.tname(iv) not in FAILING_FIRST]
    for iv in (SINGLES if full_report else order):
        a_ = m8.prun(X, {}, iv, dctx, pm, gmn, marg)[0]; n_ = m7.NET_ANS[m7.tname(iv)][:len(X)]
        ag = (a_ == n_).float().mean().item()
        if ag < TOL:
            rep["single_fail"][m7.tname(iv)] = [round(ag, 3), m7.fail_class(m7.classify(a_, n_, m7.NET_MARGIN[m7.tname(iv)][:len(X)]))]
            if not full_report:
                if m7.tname(iv) not in FAILING_FIRST:
                    FAILING_FIRST.append(m7.tname(iv))
                return False, rep
    _, dm = m8.prun(Dm, {})
    nf, st_f = 0, []
    use = range(len(PAIRS)) if (full_report or SCR_P is None) else SCR_P
    maxf = MAXF if (full_report or SCR_P is None) else MAXF_S
    for j in use:
        st, (n_, mg) = PAIRS[j], NETP[j]
        a_ = m8.prun(Xm, {}, ("multi", st), dm, pm, gmn, marg)[0]
        ag = (a_ == n_).float().mean().item()
        if ag < TOL:
            nf += 1; st_f.append((round(ag, 3), " + ".join(map(m7.tname, st)), m7.fail_class(m7.classify(a_, n_, mg))))
            if nf > maxf and not full_report:
                rep["pair_fail"] = nf; return False, rep
    rep["pair_fail"] = nf; rep["pair_cp99"] = round(m7.cp_lower(len(PAIRS) - nf, len(PAIRS)), 4); rep["pair_fails"] = st_f[:20]
    ok = cl >= A.clean_min and not rep["single_fail"] and nf <= maxf
    return ok, rep


# ------------------------------------------------------------------------------------------------ structure edits
def entries(c):
    out = [("lm_head", None, p) for p in c["lm_head"]]
    for l in range(L):
        out += [(("mlp", l), None, p) for p in c[l]["mlp"]]
        for s in "qk":
            for h in range(H):
                out += [((s, l, h), None, p) for p in c[l][s][h]]
    return out


def without_entry(c, e):
    c = copy.deepcopy(c); con, _, p = e
    if con == "lm_head":
        c["lm_head"].remove(p)
    elif con[0] == "mlp":
        c[con[1]]["mlp"].remove(p)
    else:
        c[con[1]][con[0]][con[2]].remove(p)
    return c


def through(p, node):
    return node in m8.PAT.findall(p)


def without_component(c, comp_):
    """comp_ = ('head', l, h) or ('mlp', l): drop every path through it, and its own inputs"""
    c = copy.deepcopy(c); node = f"attn_output-{comp_[1]}-{comp_[2]}" if comp_[0] == "head" else f"mlp-{comp_[1]}"
    keep = lambda ps: [p for p in ps if not through(p, node)]
    c["lm_head"] = keep(c["lm_head"])
    for l in range(L):
        c[l]["mlp"] = keep(c[l]["mlp"])
        for s in "qk":
            for h in range(H):
                c[l][s][h] = keep(c[l][s][h])
    if comp_[0] == "head":
        for s in "qk":
            c[comp_[1]][s][comp_[2]] = []
    else:
        c[comp_[1]]["mlp"] = []
    return c


def size(c):
    m8.derive(c)
    return dict(entries=len(entries(c)), heads=sorted(f"L{l}H{h}" for l in range(L) for h in range(H) if c[l]["v"][h]),
                mlps=[f"MLP{l}" for l in range(L) if c[l]["mlp"]])


def variability(p):
    v = m8.comp(p, m8.net_ctx)
    return ((v - v.mean((0, 1), keepdim=True)).pow(2).sum(-1).mean().sqrt() / v.norm(dim=-1).mean().clamp(min=1e-9)).item()


# ------------------------------------------------------------------------------------------------ prune
cur = copy.deepcopy(m8.cfg)
say(f"{A.model}: start {start}; pairs {len(PAIRS)} (max failures for CP99 >= {A.gate}: {MAXF}); size {size(cur)}")
ok, rep = check(cur, full_report=True); say("start check", ok, json.dumps({k: v for k, v in rep.items() if k != "pair_fails"}))
assert ok, "the starting program must pass"
hist = []
for ps in range(A.passes):
    changed = False
    comps = [] if A.skip_components else [("head", l, h) for l in reversed(range(L)) for h in range(H)] + [("mlp", l) for l in reversed(range(L))]
    for cp in comps:
        c2 = without_component(cur, cp)
        if c2 == cur:
            continue
        ok, rep = check(c2)
        say(f"pass {ps} remove {cp}: {'KEPT OUT' if ok else 'needed'} {json.dumps({k: v for k, v in rep.items() if k != 'pair_fails'})[:160]}")
        if ok:
            cur, changed = c2, True; hist.append(dict(removed=str(cp), size=size(cur)))
    es = sorted(entries(cur), key=lambda e: variability(e[2]))
    say(f"pass {ps}: {len(es)} entries to try ({round(time.perf_counter() - t0)} s)")
    if A.batch:                                                    # batched removal with bisection
        stack = [es[i:i + A.batch] for i in range(0, len(es), A.batch)][::-1]; nchk = 0
        while stack:
            chunk = [e for e in stack.pop() if e in entries(cur)]
            if not chunk:
                continue
            c2 = cur
            for e in chunk:
                c2 = without_entry(c2, e)
            ok, rep = check(c2); nchk += 1
            if ok:
                cur, changed = c2, True; hist.append(dict(removed=f"{len(chunk)} entries", size=len(entries(cur))))
            elif len(chunk) > 1:
                h_ = len(chunk) // 2; stack.append(chunk[h_:]); stack.append(chunk[:h_])
            say(f"  chunk {len(chunk)}: {'removed' if ok else ('split' if len(chunk) > 1 else 'kept ' + str(chunk[0][0]) + ' <- ' + chunk[0][2])} | entries {len(entries(cur))} | checks {nchk} | {round(time.perf_counter() - t0)} s")
            json.dump(dict(config={str(k): v for k, v in cur.items()}, history=hist), open(OUT / f"structure_min{A.tag}.json", "w"), indent=1)
        es = []
    for i, e in enumerate(es):
        if e not in entries(cur):
            continue
        c2 = without_entry(cur, e); ok, rep = check(c2)
        if ok:
            cur, changed = c2, True; hist.append(dict(removed=str(e), size=len(entries(cur))))
        if i % 20 == 0 or ok:
            say(f"  [{i}/{len(es)}] {e[0]} <- {e[2]}: {'removed' if ok else 'kept'} | entries {len(entries(cur))} | {round(time.perf_counter() - t0)} s")
        json.dump(dict(config={str(k): v for k, v in cur.items()}, history=hist), open(OUT / f"structure_min{A.tag}.json", "w"), indent=1)
    if not changed:
        break
ok, rep = check(cur, full_report=True)
summ = dict(model=A.model, size=size(cur), final=rep, seconds=round(time.perf_counter() - t0), maxf=MAXF, gate=A.gate)
say("FINAL", json.dumps(summ, default=str))
json.dump(dict(config={str(k): v for k, v in cur.items()}, history=hist, summary=summ, log=log), open(OUT / f"structure_min{A.tag}.json", "w"), indent=1, default=str)
