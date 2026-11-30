"""E004b: is the decompiler's choice between redundant routes stable across random seeds and sparsity strengths?

Runs stage-1 pruning on the planted models (ib24pa, ib24pc) for several seeds x coefficients and records which
layer-0 heads survive. Same settings as E002/E004 except seed and coefficient.
usage: python scripts/seed_sweep.py [--workers 5]
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ibdecomp import adapter  # noqa: E402
from ibdecomp.delineate_local import BASE, BASELINE_KL_FLOOR  # noqa: E402
from ibdecomp.groundtruth import pruned_nodes  # noqa: E402

PY = str(ROOT / ".venv" / "bin" / "python")
OUT = ROOT / "runs" / "E004b"
SEEDS = [0, 1, 2, 3, 4]
COEFS = [1e-4, 1e-3]
workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 5


def job(model_task, seed, coef):
    name = adapter.find_model_dir(model_task).name
    d = OUT / name / f"s{seed}_c{coef:.0e}"
    if not (d / "output.json").exists():
        d.mkdir(parents=True, exist_ok=True)
        base = json.load(open(ROOT / "runs" / "E004" / name / "baseline.json"))
        cfg = deepcopy(BASE)
        cfg.update(model_name=name, output_dir=str(d.parent), exp_name=d.name, split_mlps=False, seed=seed,
                   baseline_loss=max(base["kl"], BASELINE_KL_FLOOR), start_stage=1, end_stage=1,
                   sparsity_coef0_for_pruning=coef, sparsity_coef1_for_pruning=0, sparsity_coef2_for_pruning=0)
        yaml.dump(cfg, open(d / "config.yaml", "w"))
        with open(d / "stdout.txt", "w") as f:
            subprocess.run([PY, str(ROOT / "scripts" / "run_patching.py"), str(d / "config.yaml")], stdout=f,
                           stderr=subprocess.STDOUT, env={"OMP_NUM_THREADS": "1", "IB_THREADS": "1", "PATH": "/usr/bin:/bin"})
    o = json.load(open(d / "output.json"))
    heads = pruned_nodes(o["result_patching_config_global_iteration_0"])["heads"]
    l0 = sorted(h for (l, h) in heads if l == 0)
    return dict(model=model_task, seed=seed, coef=coef, acc=o["acc_match"],
                edges=o["result_patching_performance_global_iteration_0"]["num_edges"], layer0_heads=l0)


jobs = [(m, s, c) for m in ["ib24pa", "ib24pc"] for s in SEEDS for c in COEFS]
with ThreadPoolExecutor(workers) as ex:
    res = list(ex.map(lambda a: job(*a), jobs))
json.dump(res, open(OUT / "results.json", "w"), indent=1)
for r in res:
    print(f"{r['model']:7s} seed {r['seed']} coef {r['coef']:.0e}  acc {r['acc']:.3f}  edges {r['edges']:3d}  layer-0 heads kept {r['layer0_heads']}")
