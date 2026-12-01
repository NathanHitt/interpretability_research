"""E014 summary: anchored leaves (every node on the path relevant, D14), decompiler precision/recall, per model."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from ibdecomp.path_relevance import path_nodes_relevant
rows = {}
for f in sorted((ROOT / "runs" / "E014").glob("paths_*.json")):
    r = json.load(open(f)); m = r["model"]
    rn = {k for k, v in r["node_relevance"].items() if v["relevant"]}
    leaves, offm = [], []
    for c, ls in r["leaves"].items():
        for l in ls:
            ok = path_nodes_relevant(l["path"], rn) and (c == "lm_head" or path_nodes_relevant(c.split(".")[0].replace("L", "attn_output-").replace("H", "-") if c.startswith("L") else c, rn))
            (leaves if ok else offm).append((c, l["path"], l["change"], l["distributed"]))
    dp = r["V5"]["per_path"]
    ours = {(c, p) for c, p, ch, d in leaves if not d}
    dset = {tuple(k.split(" <- ")) for k in dp}
    rows[m] = dict(relevant_nodes=sorted(rn), paths=[f"{c} <- {p} ({ch:.3f}){' distributed' if d else ''}" for c, p, ch, d in leaves],
                   excluded_through_inert_heads=[f"{c} <- {p} ({ch:.3f})" for c, p, ch, d in offm],
                   decompiler_paths=len(dp), decompiler_relevant=sum(v["relevant"] for v in dp.values()),
                   ours=len(ours), ours_in_program=len(ours & dset), missing_from_program=sorted(f"{a} <- {b}" for a, b in ours - dset),
                   seconds=r["seconds"])
json.dump(rows, open(ROOT / "runs" / "E014" / "summary.json", "w"), indent=1)
for m, v in rows.items():
    print(f"{m}: nodes {v['relevant_nodes']}; decompiler {v['decompiler_relevant']}/{v['decompiler_paths']} relevant; "
          f"ours {v['ours_in_program']}/{v['ours']} in program; missing {v['missing_from_program']}; excluded {v['excluded_through_inert_heads']}; {v['seconds']}s")
