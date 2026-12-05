"""R2 step 3b: GPT-2 LayerNorms with a 2-cell context-free scale (start token vs every other position; D15/D16).
One at a time, then all 25 together. Same domain and agreement as r2_ln_check.py."""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
src = open(ROOT / "scripts" / "r2_ln_check.py").read()
src = src[: src.index("res = dict(inputs=")]
sys.argv = sys.argv[:1]
exec(compile(src, "r2_ln_check.py", "exec"))
# per LN: mean variance at position 0 (start token) and at all other positions
cur2 = {}
hs = [mod.register_forward_hook(lambda md, inp, o, k=k: cur2.setdefault(k, []).append(inp[0].var(-1, unbiased=False)))
      for k, mod in lns.items()]
for ids, n in batches:
    for i in range(0, len(ids), 1000):
        m(input_ids=ids[i:i + 1000])
for h in hs: h.remove()
v0 = {k: torch.cat([t[:, 0] for t in v]).mean().item() for k, v in cur2.items()}
v1 = {k: torch.cat([t[:, 1:].flatten() for t in v]).mean().item() for k, v in cur2.items()}
spread_nonbos = {k: round((torch.cat([t[:, 1:].flatten() for t in v]).max() / torch.cat([t[:, 1:].flatten() for t in v]).min()).item(), 2) for k, v in cur2.items()}


def agreement_flag(lin):
    saved = {}
    for k in lin:
        mod = lns[k]; saved[k] = mod.forward
        def fwd(x, mod=mod, k=k):
            var = torch.full(x.shape[:-1] + (1,), v1[k]); var[:, 0] = v0[k]
            return (x - x.mean(-1, keepdim=True)) / (var + mod.eps).sqrt() * mod.weight + mod.bias
        mod.forward = fwd
    seq_ok = tot = 0
    for (ids, n), b in zip(batches, base):
        p = preds(ids, n); seq_ok += (p == b).all(-1).sum().item(); tot += len(b)
    for k in lin: lns[k].forward = saved[k]
    return round(seq_ok / tot, 4)


res = dict(start_var=v0, other_var=v1, spread_excluding_start=spread_nonbos, one_at_a_time={})
for k in lns:
    res["one_at_a_time"][k] = agreement_flag([k])
    print(k, res["one_at_a_time"][k], "| non-start spread", spread_nonbos[k], "| start/other var", round(v0[k] / v1[k], 1), flush=True)
res["all_25_start_flag"] = agreement_flag(list(lns))
print("ALL 25 start-flag tables together:", res["all_25_start_flag"], flush=True)
json.dump(res, open(ROOT / "notes" / "realmodel" / "results" / "R2_ln_startflag.json", "w"), indent=1)
