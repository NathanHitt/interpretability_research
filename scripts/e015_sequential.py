"""E015 follow-up: SELF-CONSISTENT fitting. LayerNorms are approximated in forward order; each one's table is fitted
on the residual the program itself produces (all earlier LayerNorms already approximated), not on the network's.
Every LayerNorm = constant or 2-cell start-token table (self-contained). Exhaustive agreement as E008/E015."""
import json, sys
from collections import defaultdict
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
src = open(ROOT / "scripts" / "e015_ln_table.py").read()
src = src[: src.index("res = dict(model=name")]
sys.argv = sys.argv[:1]
exec(compile(src, "e015_ln_table.py", "exec"))
ORDER = ["L0.ln_1", "L0.ln_2", "L1.ln_1", "L1.ln_2", "ln_f"]


def run_sequential(choice):
    """choice: {ln: 'constant' | 'start_flag'}; returns (agreement, fitted tables)."""
    tables, saved = {}, {}
    curS = {}
    for k in ORDER:
        # record this LN's scale under the program built so far (earlier LNs approximated, this and later exact)
        rec = []
        h = lns[k].register_forward_hook(lambda mod, inp, out: rec.append(1 / (inp[0].var(-1, unbiased=False) + mod.eps).sqrt()))
        for b in batches:
            for kk in tables:
                curS[kk] = torch.tensor([[tables[kk].get(a, 0.0) for a in row] for row in KEYS[choice[kk]](b).tolist()]).unsqueeze(-1)
            model(input_ids=b["ids"], position_ids=b["pos"])
        h.remove()
        sums, cnts = defaultdict(float), defaultdict(int)
        for b, s in zip(batches, rec):
            for a, v in zip(KEYS[choice[k]](b)[:, :-1].flatten().tolist(), s[:, :-1].flatten().tolist()):
                sums[a] += v; cnts[a] += 1
        tables[k] = {a: sums[a] / cnts[a] for a in sums}
        m = lns[k]; saved[k] = m.forward
        m.forward = (lambda x, m=m, k=k: (x - x.mean(-1, keepdim=True)) * curS[k] * m.weight + m.bias)
    ok = tot = 0
    for b, lb in zip(batches, base):
        for kk in tables:
            curS[kk] = torch.tensor([[tables[kk].get(a, 0.0) for a in row] for row in KEYS[choice[kk]](b).tolist()]).unsqueeze(-1)
        lo = model(input_ids=b["ids"], position_ids=b["pos"]).logits
        mask = (b["ids"] == tok.pad_token_id) | (b["ids"] == tok.eos_token_id)
        ag = (((lo > 0) == (lb > 0)).all(-1) | mask).all(-1); ok += ag.sum().item(); tot += len(ag)
    for k in saved: lns[k].forward = saved[k]
    return ok / tot, tables


C, F = "constant", "start_flag"
configs = {
    "all constant (sequential fit)": {k: C for k in ORDER},
    "L1.ln_1 start-table, others constant (sequential)": {**{k: C for k in ORDER}, "L1.ln_1": F},
    "L1.ln_1 + L0.ln_2 start-tables, others constant (sequential)": {**{k: C for k in ORDER}, "L1.ln_1": F, "L0.ln_2": F},
    "all start-tables (sequential)": {k: F for k in ORDER},
}
out = {}
for nm, cfg in configs.items():
    a, t = run_sequential(cfg)
    out[nm] = dict(agreement=round(a, 4), tables={k: {("BOS" if kk == 1 else "other" if cfg[k] == F else "all"): round(v, 3) for kk, v in t[k].items()} for k in ORDER})
    print(f"{a:.4f}  {nm}", flush=True)
json.dump(out, open(ROOT / "runs" / "E015" / "sequential_selfcontained.json", "w"), indent=1)
print(json.dumps(out["all start-tables (sequential)"], indent=1))
