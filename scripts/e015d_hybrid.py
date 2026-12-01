"""E015d: self-contained hybrid on bce_aaaastar. The problem LayerNorm (L1.ln_1) is a real normalisation computed on
the program's OWN residual (s = 1/sqrt(var(own residual) + eps)); every other LayerNorm is a constant or a 2-cell
start-token table, fitted in forward order on the program's own residual (sequential)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
src = open(ROOT / "scripts" / "e015_sequential.py").read()
src = src[: src.rindex("C, F = ")]
sys.argv = sys.argv[:1]
exec(compile(src, "e015_sequential.py", "exec"))
ORIG_ORDER = list(ORDER)
out = {}
for others in ("constant", "start_flag"):
    ORDER = [k for k in ORIG_ORDER if k != "L1.ln_1"]   # L1.ln_1 stays a true LayerNorm (on the program's residual)
    globals()["ORDER"] = ORDER
    a, _ = run_sequential({k: others for k in ORDER})
    out[f"L1.ln_1 = normalise(own residual); others {others} (sequential)"] = round(a, 4)
    print(round(a, 4), others, flush=True)
json.dump(out, open(ROOT / "runs" / "E015" / "hybrid.json", "w"), indent=1)
