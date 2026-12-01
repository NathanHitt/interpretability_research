"""E015g: phase keys for the two LayerNorms that need declared inputs (L0.ln_2, L1.ln_1) of bce_aaaastar:
(j mod 4, pos mod 4) and (j mod 4, offset mod 4), with BOS separate (≈ 17-20 cells); other LayerNorms constant;
sequential (self-consistent) fitting; exhaustive agreement."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
src = open(ROOT / "scripts" / "e015_sequential.py").read()
src = src[: src.rindex("C, F = ")]
sys.argv = sys.argv[:1]
exec(compile(src, "e015_sequential.py", "exec"))
bos = lambda b: (b["j"] == 0).long() * 100
KEYS["(j mod 4, pos mod 4)"] = lambda b: (b["j"] % 4) * 10 + b["pos"] % 4 + bos(b)
KEYS["(j mod 4, offset mod 4)"] = lambda b: (b["j"] % 4) * 10 + b["o"] % 4 + bos(b)
KEYS["(j mod 4, pos mod 8)"] = lambda b: (b["j"] % 4) * 10 + b["pos"] % 8 + bos(b)
KEYS["(j, pos mod 4)"] = lambda b: b["j"] * 10 + b["pos"] % 4
out = {}
for key in ["(j mod 4, pos mod 4)", "(j mod 4, offset mod 4)", "(j mod 4, pos mod 8)", "(j, pos mod 4)"]:
    cfg = {k: "constant" for k in ORDER}; cfg["L0.ln_2"] = key; cfg["L1.ln_1"] = key
    a, _ = run_sequential(cfg)
    cells = len({v for b in batches for v in KEYS[key](b)[:, :-1].flatten().tolist()})
    out[key] = dict(agreement=round(a, 4), cells_per_LN=cells)
    print(f"{a:.4f}  {key}  ({cells} cells)", flush=True)
json.dump(out, open(ROOT / "runs" / "E015" / "phase_keys.json", "w"), indent=1)
