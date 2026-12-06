"""M7-14c: edit suite for 14's accepted-form MLP0 (count table + per-count slope), edits compiled by optimising MLP0."""
import importlib.util, json, sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.argv = [sys.argv[0], "14"]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py"); m7 = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m7)
except ImportError:
    pass
torch.set_grad_enabled(False)
rw = dict(att={}, mlp={}); rw["mlp"][0] = m7.add_taylor(rw, 0, m7.build_table(rw, 0, ("pos", "cnt0_2")), "cnt0_2")
r_opt = m7.table_edit_suite_opt(rw, 0, n_edits=60); print("optimised mapping:", r_opt, flush=True)
json.dump(dict(form="table[pos, count] + slope per count", optimise=r_opt), open(ROOT / "runs/M7/14/edit_suite.json", "w"), indent=1)
