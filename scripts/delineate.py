"""Run the local coefficient search (stages 1-3) for several converted InterpBench models concurrently.
usage: python scripts/delineate.py <exp_id> <case_id> [<case_id> ...] [--workers 7] [--split_mlps 0|1]
Outputs: runs/<exp_id>/<model_name>/{baseline.json, expNNN/, summary.json}, runs/<exp_id>/driver.log
"""
import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ibdecomp import adapter  # noqa: E402
from ibdecomp.delineate_local import Series  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("exp_id")
ap.add_argument("cases", nargs="+")
ap.add_argument("--workers", type=int, default=7)
ap.add_argument("--split_mlps", type=int, default=1)
ap.add_argument("--granularity", type=int, default=8)
ap.add_argument("--max_stage1", type=int, default=16)
ap.add_argument("--max_parents", type=int, default=6)
ap.add_argument("--tries", type=int, default=2)
ap.add_argument("--full_names", type=int, default=0, help="1: positional args are full saved-model dir names")
ap.add_argument("--paper_defaults", type=int, default=0, help="1: Huang et al. settings for their own LayerNorm models")
a = ap.parse_args()

out = adapter.ROOT / "runs" / a.exp_id
out.mkdir(parents=True, exist_ok=True)
logf = open(out / "driver.log", "a")
lk = threading.Lock()


def log(*xs):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in xs)
    with lk:
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()


pool = ThreadPoolExecutor(max_workers=a.workers)
threads = []
for cid in a.cases:
    name = cid if a.full_names else adapter.find_model_dir(f"ib{cid}").name
    extra = dict(linear_LN=True, lr_LN_var_for_pruning=0.1) if a.paper_defaults else None
    s = Series(name, out / name, pool, a.granularity, a.max_stage1, a.max_parents, a.tries, bool(a.split_mlps), log, extra)

    def go(s=s):
        try:
            s.run()
        except Exception as e:  # noqa
            import traceback
            log(f"[{s.model_name}] DRIVER ERROR {e!r}\n{traceback.format_exc()}")

    t = threading.Thread(target=go)
    t.start()
    threads.append(t)
for t in threads:
    t.join()
log("ALL DONE")
