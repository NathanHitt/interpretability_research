"""E015e: smallest declared inputs per LayerNorm when its scale is absorbed into context-free lines (D15).
Greedy descent on a ladder of keys; sequential (self-consistent) fitting; exhaustive agreement >= 0.90."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
src = open(ROOT / "scripts" / "e015_sequential.py").read()
src = src[: src.rindex("C, F = ")]
sys.argv = sys.argv[:1]
exec(compile(src, "e015_sequential.py", "exec"))
KEYS["(j mod 4, position)"] = lambda b: (b["j"] % 4 + 4 * (b["j"] == 0).long()) * 1000 + b["pos"]
KEYS["(j, position)"] = lambda b: b["j"] * 1000 + b["pos"]
LADDER = ["constant", "start_flag", "j mod 4", "j (count so far)", "abs position", "(j mod 4, position)", "(j, position)"]
cells = {}
for key in LADDER:
    vals = set()
    for b in batches:
        vals |= set(KEYS[key](b)[:, :-1].flatten().tolist())
    cells[key] = len(vals)
TOL = 0.90
choice = {k: "(j, position)" for k in ORDER}
log = []
a0, _ = run_sequential(dict(choice))
log.append(("all exact tables", dict(choice), round(a0, 4)))
print("start", round(a0, 4), flush=True)
# importance order: least important first (from E008 one-at-a-time linearisation: L1.ln_2 1.0, ln_f 0.997, L0.ln_1 0.984, L0.ln_2 0.899, L1.ln_1 0.585)
for k in ["L1.ln_2", "ln_f", "L0.ln_1", "L0.ln_2", "L1.ln_1"]:
    for key in LADDER:
        trial = dict(choice); trial[k] = key
        a, _ = run_sequential(trial)
        log.append((f"{k} -> {key}", dict(trial), round(a, 4)))
        print(f"{a:.4f}  {k} -> {key}", flush=True)
        if a >= TOL:
            choice = trial
            break
final, _ = run_sequential(dict(choice))
out = dict(tolerance=TOL, cells=cells, final_choice=choice, final_agreement=round(final, 4),
           total_cells=sum(cells[v] for v in choice.values()), log=log)
json.dump(out, open(ROOT / "runs" / "E015" / "absorb_greedy.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "log"}, indent=1))
