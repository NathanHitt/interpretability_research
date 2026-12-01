"""E015 follow-up: fully self-contained LayerNorm settings on bce_aaaastar (no LayerNorm uses the network's scale).
Every LayerNorm gets a constant or a 2-cell start-token table; exhaustive agreement (as E008/E015)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
src = open(ROOT / "scripts" / "e015_ln_table.py").read()
src = src[: src.index("res = dict(model=name")]  # reuse setup, fit() and agreement()
sys.argv = sys.argv[:1]
exec(compile(src, "e015_ln_table.py", "exec"))
C, F = "constant", "start_flag"
configs = {
    "problem LN (L1.ln_1) start-table, others exact [not self-contained]": {"L1.ln_1": F},
    "all LNs constant (decompiler's linear LN)": {k: C for k in lns},
    "L1.ln_1 start-table, all others constant": {**{k: C for k in lns}, "L1.ln_1": F},
    "L1.ln_1 + L0.ln_2 start-tables, others constant": {**{k: C for k in lns}, "L1.ln_1": F, "L0.ln_2": F},
    "all LNs start-table": {k: F for k in lns},
}
out = {}
for name_, cfg in configs.items():
    out[name_] = round(agreement({k: (key, fit(k, key)[0]) for k, key in cfg.items()}), 4)
    print(f"{out[name_]:.4f}  {name_}", flush=True)
json.dump(out, open(ROOT / "runs" / "E015" / "joint_selfcontained.json", "w"), indent=1)
