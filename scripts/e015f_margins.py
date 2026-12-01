"""E015f: network decision margins (smallest |logit|) at decision positions (j%4==0) vs others, by depth j."""
import sys
from collections import defaultdict
from pathlib import Path
import torch
ROOT = Path('/Users/nathanhittesdorf/Desktop/interpretability_research')
src = open(ROOT / "scripts" / "e015_ln_table.py").read()
src = src[: src.index("res = dict(model=name")]
sys.argv = sys.argv[:1]
exec(compile(src, "e015_ln_table.py", "exec"))
m = defaultdict(list)
for b, lb in zip(batches, base):
    mg = lb.abs().min(-1).values  # smallest |logit| over output dims, per position
    for jj in range(b["j"].shape[1] - 1):
        m[(jj % 4 == 0 and jj > 0, jj // 8 * 8)].append(mg[:, jj])
for k in sorted(m):
    v = torch.cat(m[k]); print(("decision pos (j%4==0)" if k[0] else "other pos            "), "j~", k[1], "median |logit|", round(v.median().item(), 3), "10th pct", round(v.quantile(0.1).item(), 3))
