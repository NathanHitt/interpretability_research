"""E012f: is L1H1 of model 19n backed up by L1H0 + L1H2 in the network? Network change rate when swapping L1H1, with
the suspected backups intact vs replaced by their mean output (and each alone). 3 donors. -> runs/E012/backup19n.json"""
import importlib.util, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("i5", ROOT / "scripts" / "i5_head_consistency.py")
i5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(i5)
from ibdecomp.relevance import TLForward
torch.set_grad_enabled(False)
c, sd, cfg, toks = i5.setup("19n"); M = TLForward(sd, cfg); N = toks.shape[0]
allh = {(l, h) for l in range(M.L) for h in range(M.H)}
clean = i5.clean_head_outputs(M, toks); mean_out = [o.mean(0, keepdim=True) for o in clean]
g = torch.Generator().manual_seed(1); perms = [torch.randperm(N, generator=g) for _ in range(3)]
res = {}
for label, removed in [("all heads present", set()), ("L1H0 removed", {(1, 0)}), ("L1H2 removed", {(1, 2)}),
                       ("L1H0 and L1H2 removed", {(1, 0), (1, 2)})]:
    keep = allh - removed
    base = i5.answers(M, toks, keep, mean_out)
    full = i5.answers(M, toks, allh, mean_out)
    ch = [(i5.answers(M, toks, keep, mean_out, (1, 1, "swap", p, clean)) != base).any(-1).float().mean().item() for p in perms]
    res[label] = dict(accuracy_vs_full_network=round((base == full).all(-1).float().mean().item(), 4),
                      L1H1_swap_changes=round(sum(ch) / 3, 4))
json.dump(res, open(ROOT / "runs" / "E012" / "backup19n.json", "w"), indent=1); print(json.dumps(res, indent=1))
