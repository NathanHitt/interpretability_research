"""E005b: search natural InterpBench models for OR-redundant head pairs.
A pair (A, B) is OR-redundant if removing A alone and B alone each keep >=99% sequence agreement with the model, but
removing both drops it below 90%. Checked under zero and mean ablation. 20k sampled inputs (exhaustive if smaller).
usage: python scripts/redundancy_scan.py <case> [<case> ...]
"""
import itertools, json, random, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
src = open(ROOT / "scripts" / "head_necessity.py").read().split("report = {}")[0]
g = {"__file__": str(ROOT / "scripts" / "head_necessity.py"), "__name__": "hn"}; exec(compile(src, "head_necessity.py", "exec"), g)
from ibdecomp.cases import load_case
torch.set_grad_enabled(False)
out = {}
for cid in sys.argv[1:]:
    c = load_case(cid); sd, cfg = c.load_ll(); n = c.n_tokens
    if len(c.vocab) ** n <= 20_000:
        xs = [list(x) for x in itertools.product(c.vocab, repeat=n)]
    else:
        rng = random.Random(0); xs = [c.sample_input(rng) for _ in range(20_000)]
    toks = torch.tensor([[c.token_map.index("BOS")] + [c.token_map.index(v) for v in x] for x in xs])
    base = g["forward"](sd, cfg, toks, {})
    heads = [(l, h) for l in range(cfg["n_layers"]) for h in range(cfg["n_heads"])]
    found = []
    for mode in ("zero", "mean"):
        single = {hd: (g["forward"](sd, cfg, toks, {hd: mode}) == base).all(-1).float().mean().item() for hd in heads}
        ok = [hd for hd in heads if single[hd] >= 0.99]
        for a, b in itertools.combinations(ok, 2):
            both = (g["forward"](sd, cfg, toks, {a: mode, b: mode}) == base).all(-1).float().mean().item()
            if both < 0.90:
                found.append(dict(mode=mode, pair=[f"L{a[0]}H{a[1]}", f"L{b[0]}H{b[1]}"], single=[round(single[a], 4), round(single[b], 4)], both=round(both, 4)))
    out[cid] = found
    print(f"case {cid} ({c.description[:40]}): {len(heads)} heads, OR-redundant pairs: {found if found else 'none'}", flush=True)
json.dump(out, open(ROOT / "runs" / "E005_redundancy_scan.json", "w"), indent=1)
