"""M14: the UNPRUNED self-contained program = every path into every consumer (experiment_log M14).
paths(l) = paths reaching the residual before layer l: wte, wpe, mlp-l' (l' < l), attn_output-l'-h-<p> for p in paths(l').
Every head's q / k gets paths(l), every MLP gets paths(l) + this layer's heads, the readout gets paths(L).
With every path listed the stand-ins hold only constants (biases), so the program equals the network: any failure
under an intervention is a program-side translation bug, not a missing part.
usage: python scripts/m14_full_structure.py <model> <L> <H>  -> runs/M14/<model>/structure_full.json"""
import json, sys
from pathlib import Path
model, L, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ROOT = Path(__file__).resolve().parents[1]
P = {0: ["wte", "wpe"]}
for l in range(1, L + 1):
    P[l] = list(P[l - 1]) + [f"attn_output-{l - 1}-{h}-{p}" for h in range(H) for p in P[l - 1]] + [f"mlp-{l - 1}"]
cfg = {}
for l in range(L):
    mid = list(P[l]) + [f"attn_output-{l}-{h}-{p}" for h in range(H) for p in P[l]]
    cfg[str(l)] = dict(q={str(h): list(P[l]) for h in range(H)}, k={str(h): list(P[l]) for h in range(H)},
                       v={str(h): list(P[l]) for h in range(H)}, mlp=mid)
cfg["lm_head"] = list(P[L])
out = ROOT / "runs/M14" / model; out.mkdir(parents=True, exist_ok=True)
json.dump(dict(config=cfg, size=sum(len(v) for v in P.values()), note="unpruned: every path"), open(out / "structure_full.json", "w"), indent=1)
print(model, "readout paths", len(P[L]), "->", out / "structure_full.json")
