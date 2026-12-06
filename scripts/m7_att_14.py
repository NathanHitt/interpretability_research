"""M7-14b: L0H0 attention of 14 as positional pattern + first-order (and 2nd-order) token offset, with MLP0 = count table
+ per-count slope. Full M7 suite."""
import importlib.util, json, sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0], "14"]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py")
m7 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m7)
except ImportError:
    pass
torch.set_grad_enabled(False)
NET, ALL, T = m7.NET, m7.ALL, m7.T
MASK = m7.MASK
_, r = m7.run(ALL, NET)
S = r[("S", 0)][:, 0]                                                   # [B, T, T] scores of L0H0
S0 = S.mean(0)
P0 = S0.masked_fill(~MASK, float("-inf")).softmax(-1)
def first(Sb):
    d = (Sb - S0).masked_fill(~MASK, 0.0)
    return P0 * (1 + d - (P0 * d).sum(-1, keepdim=True))
def second(Sb):
    d = (Sb - S0).masked_fill(~MASK, 0.0)
    w = P0 * (1 + d + d ** 2 / 2); return w / w.sum(-1, keepdim=True)
dS = (S - S0).masked_fill(~MASK, 0.0)
print("score deviation |dS|: mean", round(dS.abs().mean().item(), 4), "max", round(dS.abs().max().item(), 4), flush=True)
# MLP0 accepted form (one slope per count)
tab0 = m7.build_table(NET, 0, ("pos", "cnt0_2"))
def mlp0_form(rw):
    return m7.add_taylor(rw, 0, m7.build_table(rw, 0, ("pos", "cnt0_2")), "cnt0_2")
WATCH = ["qk q 0 0 wpe", "qk k 0 0 wte", "value 0 0 2"]
out = {}
for nm, P in [("P0 only (positional pattern)", (lambda Sb: P0.expand_as(Sb))), ("P0 + first-order token offset", first),
              ("P0 + second-order offset", second)]:
    rw = dict(att={(0, 0): P}, mlp={})
    rw["mlp"][0] = mlp0_form(rw)                                       # table / slopes rebuilt under this attention
    ca = m7.clean_agree(rw); res = m7.evaluate(rw)
    fails = {k: [round(v[0], 3), round(v[1], 3)] for k, v in res.items() if v[0] < m7.TOL}
    _, rr = m7.run(ALL, rw)
    tv = ((rr["A"][0][:, 0] - r["A"][0][:, 0]).abs().sum(-1) / 2)[:, 1:].mean().item()
    out[nm] = dict(attention_TV_vs_network=round(tv, 5), clean=[round(ca[0], 5), round(ca[1], 5)],
                   passing=f"{len(res) - len(fails)}/{len(res)}", failing=fails, watch={w: [round(res[w][0], 3), round(res[w][1], 3)] for w in WATCH})
    print(nm, "| att TV", out[nm]["attention_TV_vs_network"], "| clean", out[nm]["clean"], "| passing", out[nm]["passing"],
          "| watch", out[nm]["watch"], "| other fails", {k: v for k, v in fails.items() if k not in WATCH}, flush=True)
json.dump(out, open(ROOT / "runs/M7/14/att_variants.json", "w"), indent=1)
