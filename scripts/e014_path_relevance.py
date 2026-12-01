"""E014: path-level relevance checker — validation (V1-V5) and full run. usage: e014_path_relevance.py <model> [...]"""
import importlib.util, json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("i5", ROOT / "scripts" / "i5_head_consistency.py")
i5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(i5)
from ibdecomp.path_relevance import PathRelevance, cname, parse_cname, relevant_leaf_paths, PAT  # noqa: E402
from ibdecomp.relevance import head_relevance  # noqa: E402
torch.set_grad_enabled(False)
torch.set_num_threads(3)


def decompiler_paths(name):
    exp_id, prefix = i5.ORIG_RUNS[name]
    d = next((ROOT / "runs" / exp_id).glob(prefix + "*"))
    ch = json.load(open(d / "summary.json"))["chosen"][3]
    cfg = json.load(open(d / ch / "output.json"))["result_patching_config_global_iteration_2"]
    out = set()
    for l, v in cfg.items():
        if l == "lm_head":
            out |= {("lm_head", p) for p in v}
            continue
        l = int(l)
        for h, ps in v["v"].items():
            out |= {(f"L{l}H{h}.v", p) for p in ps}
        for h, prs in v["qk"].items():
            for a, b in prs:
                out |= {(f"L{l}H{h}.q", a), (f"L{l}H{h}.k", b)}
        for h, ps in v["k"].items():
            out |= {(f"L{l}H{h}.k", p) for p in ps}
        out |= {(f"mlp-{l}", p) for p in v["mlp"]}
    return out, f"{exp_id}/{d.name}/{ch}"


def main(name):
    t0 = time.perf_counter()
    c, sd, cfg, toks = i5.setup(name)
    R = PathRelevance(sd, cfg, toks)
    out = dict(model=name, task=c.description, inputs=R.N, delta=R.delta, donors=len(R.perms), validation={})
    V = out["validation"]
    idx = torch.arange(min(2000, R.N))
    ident = torch.arange(R.N)
    # V1 identity
    worst = 0.0
    for con in [("lm_head",), ("head", R.L - 1, 0, "v"), ("head", R.L - 1, 0, "q"), ("mlp", 0)]:
        for p in R.first_order_sources(con)[:6]:
            worst = max(worst, (R.preds(con, p, ident, idx) != R.base[idx]).any(-1).float().mean().item())
    V["V1_identity_max_change"] = worst
    # V2a: all first-order sources jointly == swapping the consumer's whole input (computed directly)
    perm = R.perms[0]
    mism = {}
    for con in [("lm_head",), ("head", R.L - 1, 0, "v"), ("head", R.L - 1, 0, "k"), ("mlp", R.L - 1)]:
        a = R.preds(con, R.first_order_sources(con), perm, idx)
        if con[0] == "lm_head":
            d = R.final[perm[idx]] - R.final[idx]
        elif con[0] == "mlp":
            d = R.mid[con[1]][perm[idx]] - R.mid[con[1]][idx]
        else:
            d = R.pre[con[1]][perm[idx]] - R.pre[con[1]][idx]
        b = R._run(con, d, idx)
        mism[cname(con)] = (a != b).any(-1).float().mean().item()
    V["V2a_all_sources_vs_whole_input_mismatch"] = mism
    # V2b: all children of a head path jointly == the path
    mism = {}
    for con in [("lm_head",), ("head", R.L - 1, 0, "v")]:
        for p in [s for s in R.first_order_sources(con) if s.startswith("attn_output")][-2:]:
            a = R.preds(con, R.children(p), perm, idx); b = R.preds(con, p, perm, idx)
            mism[f"{cname(con)} <- {p}"] = (a != b).any(-1).float().mean().item()
    V["V2b_children_vs_parent_mismatch"] = mism
    # full search
    t1 = time.perf_counter()
    res = R.run(anchored=True)
    out["search_seconds"], out["checks"] = round(time.perf_counter() - t1, 1), R.n_checks
    out["node_relevance"] = {k: dict(relevant=v[0], change=round(v[1], 5), exact=v[2]) for k, v in R.nodes.items()}
    # diagnostic: level-1 edges into INERT nodes that are relevant under input-path swaps (off-manifold sensitivity)
    inert = [k for k, v in R.nodes.items() if not v[0]]
    diag = {}
    for nd in inert:
        cons = [("head", int(nd.split("-")[1]), int(nd.split("-")[2]), s_) for s_ in "qkv"] if nd.startswith("attn") else [("mlp", int(nd[4:]))]
        for con in cons:
            for src_ in R.first_order_sources(con):
                rel, frac, _ = R.check(con, src_)
                if rel:
                    diag[f"{cname(con)} <- {src_}"] = round(frac, 5)
    out["diagnostic_inert_node_input_edges_relevant"] = diag
    out["relevant"] = {c_: {p: r for p, r in ps.items() if r["relevant"]} for c_, ps in res.items()}
    out["leaves"] = {c_: v for c_, v in relevant_leaf_paths(res).items() if v}
    for c_, ls in out["leaves"].items():  # exact change fractions for the finest relevant paths
        for l_ in ls:
            l_["change"] = round(R.check(parse_cname(c_), l_["path"], early_exit=False)[1], 4)
    # V3 head level: head relevant (relevance.py) vs any relevant outgoing edge of the head
    hr, _ = head_relevance(sd, cfg, toks, delta=R.delta, n_donors=len(R.perms), order_by_attribution=False)
    V3 = {}
    for (l, h), r in hr.items():
        name_h = f"attn_output-{l}-{h}"
        outgoing = [c_ for c_, ps in res.items() if ps.get(name_h, {}).get("relevant")]
        incoming = [c_ for c_ in res if c_.startswith(f"L{l}H{h}.") and any(r2["relevant"] and r2["level"] == 1 for r2 in res[c_].values())]
        V3[f"L{l}H{h}"] = dict(head_relevant=r["relevant"], relevant_outgoing_edges=outgoing, has_relevant_input_edge=bool(incoming))
    out["V3_head_vs_edges"] = V3
    # V5 decompiler program paths: relevance of each, and recall of our finest relevant paths
    dp, src = decompiler_paths(name)
    prec = {}
    for con, p in sorted(dp):
        r = res.get(con, {}).get(p)
        if r is None:  # e.g. a path into an inert node (not searched in the anchored mode)
            rel, frac, _ = R.check(parse_cname(con), p)
            r = dict(relevant=rel, change=round(frac, 5))
        prec[f"{con} <- {p}"] = dict(relevant=r["relevant"], change=r["change"])
    ours = {(c_, l_["path"]) for c_, ls in out["leaves"].items() for l_ in ls if not l_["distributed"]}
    out["V5"] = dict(decompiler_program=src, decompiler_paths=len(dp),
                     decompiler_paths_relevant=sum(v["relevant"] for v in prec.values()),
                     per_path=prec, our_finest_relevant_paths=len(ours),
                     our_paths_in_decompiler_program=len(ours & dp),
                     our_paths_missing_from_program=sorted(f"{a} <- {b}" for a, b in ours - dp))
    out["seconds"] = round(time.perf_counter() - t0, 1)
    dst = ROOT / "runs" / "E014"; dst.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dst / f"paths_{name}.json", "w"), indent=1)
    print(json.dumps(dict(model=name, validation=V, seconds=out["seconds"], checks=out["checks"],
                          leaves=out["leaves"], V5={k: v for k, v in out["V5"].items() if k != "per_path"})), flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        main(nm)
