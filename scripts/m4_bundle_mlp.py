"""Score hand-specified structure additions on the global-mean stand-in (all M2 tests), e.g. a head added COMPLETE
(q / k / v inputs) and read by an MLP. usage: python scripts/m4_bundle_mlp.py <model> <structure.json>"""
import copy, importlib.util, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
name, stp = sys.argv[1:3]; sys.argv = [sys.argv[0]]
spec = importlib.util.spec_from_file_location("m2", ROOT / "scripts" / "m2_fold.py")
m2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m2); rv = m2.rv
from ibdecomp.path_relevance import PathRelevance  # noqa: E402
from ibdecomp import construct  # noqa: E402
TOL = m2.TOL
c, sd, cfgm, toks = rv.i5.setup(name)
toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(21))[:m2.N_IN]]
R = PathRelevance(sd, cfgm, toks, const_test=False)
orig = rv.int_cfg(json.load(open(ROOT / "runs/V1" / name / "structure.json"))["config"])
tests = rv.build_tests(R, orig, toks) + m2.qk_tests(orig)
cfg = m2.consistent(rv.int_cfg(json.load(open(stp))["config"]))
perm = torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(9))
net = m2.network_answers_all(R, toks, tests, perm)
score = lambda cf: {n: (x == net[n]).float().mean().item() for n, x in m2.program_answers(R, cf, toks, tests, perm).items()}
cur = score(cfg); T1, T2 = "delete_q L0H0 wpe", "delete_k L0H0 wte"
print("base size", construct.config_size(cfg), "pass", sum(v >= TOL for v in cur.values()), "/", len(cur), T1, round(cur[T1], 3), T2, round(cur[T2], 3), flush=True)
def variant(h, vin, mlp_in, qk=("wpe", "wte")):
    c2 = copy.deepcopy(cfg)
    c2[0]["q"][h] = sorted(set(c2[0]["q"][h]) | set(qk)); c2[0]["k"][h] = sorted(set(c2[0]["k"][h]) | set(qk))
    c2[0]["v"][h] = sorted(set(c2[0]["v"][h]) | set(vin)); c2[0]["mlp"] = sorted(set(c2[0]["mlp"]) | set(mlp_in))
    return m2.consistent(c2)
for h in (1, 2, 3):
    for lab, vin in (("wpe", ["wpe"]), ("wte", ["wte"]), ("wpe+wte", ["wpe", "wte"])):
        c2 = variant(h, vin, [f"attn_output-0-{h}-{s}" for s in vin]); s2 = score(c2)
        print(f"L0H{h} complete (q,k: wpe+wte; v: {lab}) -> MLP0: size {construct.config_size(c2)}, pass {sum(v >= TOL for v in s2.values())},",
              T1, round(s2[T1], 3), T2, round(s2[T2], 3), "breaks", [t for t in cur if cur[t] >= TOL > s2[t]],
              "fixes", [t for t in cur if s2[t] >= TOL > cur[t]], flush=True)
