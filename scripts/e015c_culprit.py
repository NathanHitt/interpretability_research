"""E015c diagnostic: in the sequential interaction-curve setting, put ONE LayerNorm back to exact at a time.
Also break down disagreements by string length and by whether the string is in the language."""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
src = open(ROOT / "scripts" / "e015c_interaction.py").read()
src = src[: src.rindex("res = {}")]
sys.argv = sys.argv[:1]
exec(compile(src, "e015c_interaction.py", "exec"))
out = {}
for k in ORDER:
    cfg = {kk: "curves" for kk in ORDER}; cfg[k] = "exact"
    out[f"{k} exact, others curves"] = evaluate_int(cfg, True)[0]
    print(out[f"{k} exact, others curves"], k, flush=True)
json.dump(out, open(ROOT / "runs" / "E015" / "interaction_culprit.json", "w"), indent=1)
