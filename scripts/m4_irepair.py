"""M4: intervention-aware structure repair. The pre-check repair (construct.repair_precheck) only looks at clean answers;
this one looks at the full fixed test list of M2 (swaps, deletions, value settings, q / k constant replacements) on the
global-mean stand-in, so it can find inputs a consumer only needs once an intervention moves it off its clean operating
point. See experiment_log M4.
Each round: try every excluded leaf path into every program consumer (q / k of program heads, MLPs, unembedding) and
every missing head bundle; keep the candidate that passes the most tests (ties: mean agreement), provided no test that
passes drops below TOL. Stop when nothing raises the pass count.
usage: python scripts/m4_irepair.py <model> <structure.json> [--budget 6] -> runs/M4/<model>/{structure.json, repair.json}"""
import argparse, copy, importlib.util, json, os, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("structure"); ap.add_argument("--budget", type=int, default=6)
a = ap.parse_args()
_argv = sys.argv; sys.argv = [sys.argv[0]]                       # import m2_fold without running its model loop
spec = importlib.util.spec_from_file_location("m2", ROOT / "scripts" / "m2_fold.py")
m2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m2)
sys.argv = _argv
rv = m2.rv
from ibdecomp.path_relevance import PathRelevance  # noqa: E402
from ibdecomp import construct  # noqa: E402
TOL = m2.TOL

name = a.model; t0 = time.perf_counter()
c, sd, cfgm, toks = rv.i5.setup(name)
toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(21))[:m2.N_IN]]
R = PathRelevance(sd, cfgm, toks, const_test=False)
orig = rv.int_cfg(json.load(open(ROOT / "runs/V1" / name / "structure.json"))["config"])
tests = rv.build_tests(R, orig, toks) + m2.qk_tests(orig)        # the same fixed list as M2 (from the unfolded structure)
st = json.load(open(a.structure)); cfg = m2.consistent(rv.int_cfg(st["config"]))
perm = torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(9))
net = m2.network_answers_all(R, toks, tests, perm)
score = lambda cf: {n: (x == net[n]).float().mean().item() for n, x in m2.program_answers(R, cf, toks, tests, perm).items()}
npass = lambda s: sum(v >= TOL for v in s.values())
cur = score(cfg)
log = [dict(step="initial", size=construct.config_size(cfg), passing=npass(cur),
            failing={k: round(v, 3) for k, v in cur.items() if v < TOL})]
print(name, log[-1], flush=True)
for it in range(a.budget):
    best = None
    cands = [(con, leaf) for con, leaf in rv.candidates(R, cfg) if not (con[0] == "head" and con[3] == "v")]
    cands += rv.head_bundles(R, cfg)
    for con, leaf in cands:
        c2 = m2.consistent(rv.add(cfg, con, leaf))
        s2 = score(c2)
        if any(cur[t] >= TOL and s2[t] < TOL for t in cur):
            continue                                              # never break a passing test
        key = (npass(s2), sum(s2.values()) / len(s2))
        if best is None or key > best[0]:
            best = (key, con, leaf, c2, s2)
    if best is None or best[0][0] <= npass(cur):
        log.append(dict(step="stop: no candidate raises the pass count")); print(name, log[-1], flush=True); break
    _, con, leaf, cfg, new = best
    log.append(dict(step=f"add {leaf} -> {con}", size=construct.config_size(cfg), passing=npass(new),
                    fixed=[t for t in new if new[t] >= TOL > cur[t]], failing={k: round(v, 3) for k, v in new.items() if v < TOL}))
    cur = new; print(name, log[-1], flush=True)
out = ROOT / "runs/M4" / name; out.mkdir(parents=True, exist_ok=True)
json.dump(dict(model=name, source=a.structure, n_tests=len(tests), log=log, final={k: round(v, 4) for k, v in cur.items()},
               seconds=round(time.perf_counter() - t0, 1)), open(out / "repair.json", "w"), indent=1, default=str)
json.dump(dict(st, size=construct.config_size(cfg), config={str(k): v for k, v in cfg.items()}, m4_repair=log[1:]),
          open(out / "structure.json", "w"), indent=1, default=str)
print(name, "final size", construct.config_size(cfg), "passing", npass(cur), "/", len(tests), "seconds", round(time.perf_counter() - t0, 1), flush=True)
