"""E015f diagnostic: where does the 14-coefficient behaviour-fitted regression disagree with the network?
Breakdown by string length n, by n mod 4 (membership), by offset bucket, and by position of the first wrong token."""
import json, sys
from collections import defaultdict
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
src = open(ROOT / "scripts" / "e015f_regression.py").read()
src = src[: src.index("res = dict(features=")]
sys.argv = sys.argv[:1]
exec(compile(src, "e015f_regression.py", "exec"))
for p in model.parameters():
    p.requires_grad_(False)
ng = len(GROUPS)
params = behaviour_fit(ols_sequential(ng), ng)
saved = install(params)
by_n, by_mod, by_off, first_wrong = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), defaultdict(int)
with torch.no_grad():
    for i, (b, lb) in enumerate(zip(batches, base)):
        state["i"] = i
        lo = model(input_ids=b["ids"], position_ids=b["pos"]).logits
        mask = (b["ids"] == tok.pad_token_id) | (b["ids"] == tok.eos_token_id)
        tokok = ((lo > 0) == (lb > 0)).all(-1) | mask
        ag = tokok.all(-1)
        n = int(b["n"][0, 0]); 
        for r in range(len(ag)):
            o = int(b["o"][r, 0])
            for d, key in ((by_n, n), (by_mod, n % 4), (by_off, o // 25 * 25)):
                d[key][0] += int(ag[r]); d[key][1] += 1
            if not ag[r]:
                first_wrong[int((~tokok[r]).nonzero()[0])] += 1
uninstall(saved)
f = lambda d: {k: round(v[0] / v[1], 3) for k, v in sorted(d.items())}
out = dict(by_length=f(by_n), by_length_mod4=f(by_mod), by_offset_bucket=f(by_off),
           first_wrong_position_hist=dict(sorted(first_wrong.items())))
json.dump(out, open(ROOT / "runs" / "E015" / "regression_diag.json", "w"), indent=1)
print(json.dumps(out, indent=1))
