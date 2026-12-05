"""Locate what a failing test needs (network-space global-mean stand-in, as in M4). For one target test: score every
single-path addition (incl. MLP bundles: a missing MLP added with all its leaf inputs, read by the unembedding), report
the target's agreement and which passing tests each addition breaks; then try pairs among the best singles.
usage: python scripts/m4_locate.py <model> <structure.json> "<target test name>" -> runs/M4/<model>_diag/locate.json"""
import copy, importlib.util, itertools, json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
name, stp, target = sys.argv[1:4]
sys.argv = [sys.argv[0]]
spec = importlib.util.spec_from_file_location("m2", ROOT / "scripts" / "m2_fold.py")
m2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m2); rv = m2.rv
from ibdecomp.path_relevance import PathRelevance  # noqa: E402
from ibdecomp import construct  # noqa: E402
TOL = m2.TOL; t0 = time.perf_counter()
c, sd, cfgm, toks = rv.i5.setup(name)
toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(21))[:m2.N_IN]]
R = PathRelevance(sd, cfgm, toks, const_test=False)
orig = rv.int_cfg(json.load(open(ROOT / "runs/V1" / name / "structure.json"))["config"])
tests = rv.build_tests(R, orig, toks) + m2.qk_tests(orig)
assert target in [t[0] if isinstance(t, tuple) else t for t in tests] or True
cfg = m2.consistent(rv.int_cfg(json.load(open(stp))["config"]))
perm = torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(9))
net = m2.network_answers_all(R, toks, tests, perm)
assert target in net, (target, [k for k in net if "L0H0" in k])
score = lambda cf: {n: (x == net[n]).float().mean().item() for n, x in m2.program_answers(R, cf, toks, tests, perm).items()}
cur = score(cfg); print("initial target", round(cur[target], 3), flush=True)
cands = [(con, leaf) for con, leaf in rv.candidates(R, cfg) if not (con[0] == "head" and con[3] == "v")] + rv.head_bundles(R, cfg)
for l in range(R.L):                                   # MLP bundles: a missing MLP with all its leaf inputs, read by the unembedding
    if not cfg[l]["mlp"]:
        srcs = [leaf for s_ in R.first_order_sources(("mlp", l)) for leaf in construct._expand(R, s_) if leaf.count("attn_output") <= 1]
        cands.append((("mlpbundle", l), srcs))
def apply(cf, con, leaf):
    if con[0] == "mlpbundle":
        c2 = copy.deepcopy(cf); c2[con[1]]["mlp"] = list(leaf); c2["lm_head"].append(f"mlp-{con[1]}"); return c2
    return rv.add(cf, con, leaf)
rows = []
for con, leaf in cands:
    s2 = score(m2.consistent(apply(cfg, con, leaf)))
    rows.append(dict(cand=f"{con} <- {leaf if isinstance(leaf, str) else f'{len(leaf)} paths'}", target=round(s2[target], 3),
                     breaks=[t for t in cur if cur[t] >= TOL > s2[t]], fixes=[t for t in cur if s2[t] >= TOL > cur[t]], _c=(con, leaf)))
rows.sort(key=lambda r: -r["target"])
for r in rows[:15]:
    print(r["target"], r["cand"], "breaks", r["breaks"], "fixes", r["fixes"], flush=True)
pairs = []
for a_, b_ in itertools.combinations(rows[:8], 2):
    c2 = m2.consistent(apply(apply(cfg, *a_["_c"]), *b_["_c"])); s2 = score(c2)
    pairs.append(dict(cand=[a_["cand"], b_["cand"]], target=round(s2[target], 3), breaks=[t for t in cur if cur[t] >= TOL > s2[t]]))
pairs.sort(key=lambda r: -r["target"])
for r in pairs[:6]:
    print("PAIR", r["target"], r["cand"], "breaks", r["breaks"], flush=True)
out = ROOT / "runs/M4" / f"{name}_diag"; out.mkdir(parents=True, exist_ok=True)
json.dump(dict(target=target, initial=cur[target], singles=[{k: v for k, v in r.items() if k != "_c"} for r in rows], pairs=pairs,
               seconds=round(time.perf_counter() - t0, 1)), open(out / "locate.json", "w"), indent=1, default=str)
print("seconds", round(time.perf_counter() - t0, 1))
# greedy on the target only (never break a passing test), up to 5 additions
gcfg, gcur, steps = cfg, cur, []
for _ in range(5):
    best = None
    for con, leaf in cands:
        c2 = m2.consistent(apply(gcfg, con, leaf))
        if c2 == gcfg: continue
        s2 = score(c2)
        if any(cur[t] >= TOL > s2[t] for t in cur): continue
        if best is None or s2[target] > best[0]: best = (s2[target], con, leaf, c2, s2)
    if best is None or best[0] <= gcur[target] + 0.005: break
    gcur, gcfg = best[4], best[3]
    steps.append(dict(add=f"{best[1]} <- {best[2] if isinstance(best[2], str) else 'bundle'}", target=round(best[0], 3),
                      size=construct.config_size(gcfg), passing=sum(v >= TOL for v in gcur.values())))
    print("GREEDY", steps[-1], flush=True)
    if best[0] >= TOL: break
json.dump(dict(steps=steps, config={str(k): v for k, v in gcfg.items()}, size=construct.config_size(gcfg)),
          open(out / "greedy.json", "w"), indent=1, default=str)
