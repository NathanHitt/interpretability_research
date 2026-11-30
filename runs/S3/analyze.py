"""S3 analysis: target-sparsity schedule (one run) vs stage-1 coefficient sweep (E002/E004).
usage: .venv/bin/python runs/S3/analyze.py [suffix=_s0]"""
import glob, json, os, sys
import yaml
ROOT = "/Users/nathanhittesdorf/Desktop/interpretability_research"
sys.path.insert(0, ROOT + "/src")
from ibdecomp.groundtruth import pruned_nodes  # noqa: E402

suffix = sys.argv[1] if len(sys.argv) > 1 else "_s0"
REF = [("E002", "ib24"), ("E002", "ib103"), ("E002", "ib13"), ("E002", "ib14"), ("E002", "ib7"), ("E004", "ib24pa")]


def runtime(d):
    """true run time: args.json (written at run start) -> output.json (written at end)"""
    return os.path.getmtime(d + "/output.json") - os.path.getmtime(d + "/args.json")


res = {}
for exp, m in REF:
    sd = glob.glob(f"{ROOT}/runs/{exp}/{m}-*")[0]
    sweep = []
    for e in sorted(glob.glob(sd + "/exp*")):
        if not os.path.exists(e + "/output.json"):
            continue
        c = yaml.safe_load(open(e + "/config.yaml"))
        if c["start_stage"] != 1:
            continue
        o = json.load(open(e + "/output.json"))
        cfg = o["result_patching_config_global_iteration_0"]
        sweep.append(dict(exp=os.path.basename(e), coef=c["sparsity_coef0_for_pruning"], acc=o["acc_match"],
                          edges=o["result_patching_performance_global_iteration_0"]["num_edges"], secs=runtime(e),
                          heads=pruned_nodes(cfg)["heads"]))
    good = [r for r in sweep if r["acc"] >= 0.9]
    sbest = min(good, key=lambda r: (r["edges"], -r["acc"])) if good else None
    rd = f"{ROOT}/runs/S3/{m}{suffix}"
    row = dict(model=os.path.basename(sd), sweep_runs=len(sweep), sweep_secs=round(sum(r["secs"] for r in sweep)),
               sweep_mean_run_secs=round(sum(r["secs"] for r in sweep) / max(len(sweep), 1)),
               sweep_best=None if sbest is None else {k: sbest[k] for k in ("exp", "edges", "acc", "heads")},
               sweep_frontier=sorted([(r["edges"], round(r["acc"], 3)) for r in sweep]))
    if os.path.exists(rd + "/output.json"):
        o = json.load(open(rd + "/output.json"))
        ck = o.get("target_schedule_checkpoints", [])
        row["schedule_secs"] = round(runtime(rd))
        row["schedule_run_equivalents"] = round(row["schedule_secs"] / max(row["sweep_mean_run_secs"], 1), 2)
        row["checkpoints"] = [{k: c[k] for k in ("step", "target", "expected_edges", "num_edges_pos", "acc_match_pos",
                                                 "num_edges_topk", "acc_match_topk")} for c in ck]
        for b in ("pos", "topk"):
            g = [c for c in ck if c[f"acc_match_{b}"] >= 0.9]
            if g:
                bb = min(g, key=lambda c: (c[f"num_edges_{b}"], -c[f"acc_match_{b}"]))
                row[f"schedule_best_{b}"] = dict(step=bb["step"], edges=bb[f"num_edges_{b}"], acc=bb[f"acc_match_{b}"],
                                                 heads=pruned_nodes(bb[f"config_{b}"])["heads"])
            else:
                row[f"schedule_best_{b}"] = None
        # final program from the run's own testing block (upstream binarisation at the end)
        row["final"] = dict(edges=o["result_patching_performance_global_iteration_0"]["num_edges"], acc=o["acc_match"])
    res[m] = row

json.dump(res, open(f"{ROOT}/notes/speedups/results/S3_target_schedule{suffix}.json", "w"), indent=1)
print(f"{'model':8s} {'sweep runs':>10s} {'sweep s':>8s} {'best@0.9 sweep':>16s} {'sched s':>8s} {'run-eq':>6s} "
      f"{'best@0.9 pos':>14s} {'best@0.9 topk':>14s}")
for m, r in res.items():
    sb = r["sweep_best"]
    fmt = lambda b: "-" if not b else f"{b['edges']}e/{b['acc']:.3f}"
    print(f"{m:8s} {r['sweep_runs']:>10d} {r['sweep_secs']:>8d} {fmt(sb):>16s} {r.get('schedule_secs', '-')!s:>8s} "
          f"{r.get('schedule_run_equivalents', '-')!s:>6s} {fmt(r.get('schedule_best_pos')):>14s} {fmt(r.get('schedule_best_topk')):>14s}")
    if sb:
        print(f"          heads: sweep {sb['heads']} | pos {(r.get('schedule_best_pos') or {}).get('heads')} | "
              f"topk {(r.get('schedule_best_topk') or {}).get('heads')}")
