"""E014b: inert vs redundant. Candidates = individually irrelevant heads/MLPs that have a relevant input-path edge
(diagnostic) or lie on an excluded relevant path. Joint whole-output swap of all candidates: irrelevant -> inert;
relevant -> minimal backup groups (size <= 3). usage: e014_groups.py <model> [...]"""
import importlib.util, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("i5", ROOT / "scripts" / "i5_head_consistency.py")
i5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(i5)
from ibdecomp.path_relevance import PathRelevance, PAT  # noqa: E402
torch.set_grad_enabled(False); torch.set_num_threads(3)
for name in sys.argv[1:]:
    r = json.load(open(ROOT / "runs" / "E014" / f"paths_{name}.json"))
    s = json.load(open(ROOT / "runs" / "E014" / "summary.json")).get(name, {})
    rn = {k for k, v in r["node_relevance"].items() if v["relevant"]}
    cand = set()
    for e in r["diagnostic_inert_node_input_edges_relevant"]:
        c = e.split(" <- ")[0]
        cand.add(c.split(".")[0].replace("L", "attn_output-", 1).replace("H", "-") if c.startswith("L") else c)
    for e in s.get("excluded_through_inert_heads", []):
        cand |= {n for n in PAT.findall(e.split(" (")[0]) if (n.startswith("attn_output") or n.startswith("mlp")) and n not in rn}
    cand = sorted(cand - rn)
    c_, sd, cfg, toks = i5.setup(name)
    R = PathRelevance(sd, cfg, toks)
    joint, groups = R.backup_groups(cand)
    out = dict(model=name, relevant_nodes=sorted(rn), candidates=cand, joint_swap=dict(relevant=joint[0], change_lower_bound=round(joint[1], 4)),
               backup_groups=[list(g) for g in groups],
               verdict="redundant carriers" if joint[0] else ("inert" if cand else "no candidates"))
    if joint[0]:
        out["joint_swap_exact"] = round(R.check_nodes(cand, early_exit=False)[1], 4)
    json.dump(out, open(ROOT / "runs" / "E014" / f"groups_{name}.json", "w"), indent=1)
    print(json.dumps(out), flush=True)
