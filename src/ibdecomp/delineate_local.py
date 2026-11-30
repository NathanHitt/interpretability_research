"""Local (no-HTCondor) port of delineate_curve_for_model.py: per-model sparsity-coefficient search over the
3 pruning stages, reusing the original bookkeeping functions (determine_coef, determine_current_coef,
pareto_frontier, sample_frontier_existing, get_baseline_loss_acc).

Differences from the original (documented in notes/experiment_log.md):
  * jobs run as local subprocesses through a shared thread pool (one CPU thread each)
  * reduced budgets (configurable): granularity, stage-1 runs, stage-2/3 parents & tries per parent
  * the "zero stage" (real-LN diagnostic) is skipped: our models are LN-free so it equals stage 1
  * linear_LN=False and lr_LN_var=0 always (LN is exactly the identity after conversion)
  * early-stop KL threshold floored at BASELINE_KL_FLOOR
  * the 'abort if fewest edges at acc>=0.7 exceeds 50' rule is logged, not enforced
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from . import adapter  # noqa: F401  (paths, my_paths stub)

ROOT = adapter.ROOT
PY = str(ROOT / ".venv" / "bin" / "python")
sys.modules.setdefault("streamlit_app", types.ModuleType("streamlit_app"))
sys.modules["streamlit_app.my_paths"] = sys.modules["my_paths"]
import delineate_curve_for_model as dl  # noqa: E402

BASE = {
    "batch_size_for_pruning": 120, "device": "cpu", "length_range": [0, 150], "max_test_length": 150,
    "num_repeat_for_pruning": 12, "path_to_saved_model": str(adapter.SAVED_MODELS), "period_for_data": 3,
    "seed": 0, "training_steps0_for_pruning": 1000, "training_steps1_for_pruning": 500,
    "training_steps2_for_pruning": 500, "split_mlps": True, "lr_LN_var_for_pruning": 0.0,
    "lr_MLP_for_pruning": 0.001, "lr_oa_for_pruning": 0.002, "lr_sampler_for_pruning": 0.1,
    "linear_LN": False, "init_sample_param": 8,
}
BASELINE_KL_FLOOR = 1.0  # early-stop KL threshold floor (nats). Unigram KL of trivial tasks ~1e-3 kills runs during the normal pruning transient (KL spikes ~0.7 then recovers)
INIT_COEFS = [-1e-6, 1e-4, 1e-3, 1e-5, 1e-2, 1e-6, 1e-7, 3e-4, 3e-5]


class Series:
    def __init__(self, model_name, series_dir: Path, pool: ThreadPoolExecutor, granularity=8, max_stage1=16,
                 max_parents=6, tries_per_parent=2, split_mlps=True, log=print, extra_cfg=None):
        self.model_name, self.dir, self.pool = model_name, series_dir, pool
        self.G, self.max1, self.maxp, self.tries = granularity, max_stage1, max_parents, tries_per_parent
        self.split = split_mlps
        self.extra_cfg = extra_cfg or {}  # e.g. paper defaults for Huang et al.'s own models (LayerNorm present)
        self.lock = threading.Lock()
        self.log = lambda *a: log(f"[{model_name}]", *a)
        self.dir.mkdir(parents=True, exist_ok=True)
        # resume: completed stage-1 runs are reused (stage 1 does not depend on split_mlps); completed stage-2/3 runs
        # are reused when their split_mlps setting matches and their parent is re-selected; incomplete exp dirs are
        # moved aside.
        self.prev_stage1 = []
        self.prev_later = {2: [], 3: []}
        idx = []
        for d in sorted(self.dir.glob("exp*")):
            idx.append(int(d.name[3:]))
            if not (d / "output.json").exists():
                (self.dir / "incomplete").mkdir(exist_ok=True)
                d.rename(self.dir / "incomplete" / d.name)
                continue
            c = yaml.safe_load(open(d / "config.yaml"))
            if c["start_stage"] == 1:
                o = json.load(open(d / "output.json"))
                self.prev_stage1.append((o["acc_match"], c["sparsity_coef0_for_pruning"],
                                         o["result_patching_performance_global_iteration_0"]["num_edges"], d.name))
            elif c["start_stage"] in (2, 3) and c.get("split_mlps") == split_mlps and c.get("input_exp_path"):
                o = json.load(open(d / "output.json"))
                st = c["start_stage"]
                perf = o.get(f"result_patching_performance_global_iteration_{st - 1}")
                if perf is not None:
                    self.prev_later[st].append((o["acc_match"], c[f"sparsity_coef{st - 1}_for_pruning"], perf["num_edges"],
                                                d.name, Path(c["input_exp_path"]).name))
        self.counter = max(idx) + 1 if idx else 0

    # ------------------------------------------------------------------ job helpers
    def _new_exp(self, stage, coef, parent=None):
        with self.lock:
            name = f"exp{self.counter:03d}"
            self.counter += 1
        cfg = deepcopy(BASE)
        cfg.update(model_name=self.model_name, output_dir=str(self.dir), exp_name=name, split_mlps=self.split,
                   baseline_loss=max(self.baseline_loss, BASELINE_KL_FLOOR), start_stage=stage, end_stage=stage)
        cfg.update(self.extra_cfg)
        for s in range(3):
            cfg[f"sparsity_coef{s}_for_pruning"] = 0
        cfg[f"sparsity_coef{stage - 1}_for_pruning"] = float(coef)
        if parent is not None:
            cfg["input_exp_path"] = str(self.dir / parent)
        d = self.dir / name
        d.mkdir()
        yaml.dump(cfg, open(d / "config.yaml", "w"))
        return name

    def _run(self, name):
        d = self.dir / name
        with open(d / "stdout.txt", "w") as f:
            p = subprocess.run([PY, str(ROOT / "scripts" / "run_patching.py"), str(d / "config.yaml")],
                               stdout=f, stderr=subprocess.STDOUT, env={"OMP_NUM_THREADS": "1", "IB_THREADS": "1", "PATH": "/usr/bin:/bin", "IB_DECOMPILER": adapter.DECOMPILER})
        out = d / "output.json"
        if p.returncode != 0 or not out.exists():
            self.log(f"{name} FAILED (rc={p.returncode})")
            return None
        o = json.load(open(out))
        return o["acc_match"], o[[k for k in o if k.startswith("result_patching_performance")][-1]]["num_edges"]

    def submit(self, stage, coef, parent=None):
        name = self._new_exp(stage, coef, parent)
        fut = self.pool.submit(self._run, name)
        return name, fut

    # ------------------------------------------------------------------ stages
    def baseline(self):
        f = self.dir / "baseline.json"
        if not f.exists():
            p = subprocess.run([PY, str(ROOT / "scripts" / "baseline.py"), self.model_name, str(f)],
                               capture_output=True, text=True, env={"OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin", "IB_DECOMPILER": adapter.DECOMPILER})
            if p.returncode != 0:
                raise RuntimeError(p.stderr[-2000:])
        b = json.load(open(f))
        self.baseline_loss, self.baseline_acc = b["kl"], b["acc"]
        self.log("baseline", b)

    def stage1(self, concurrency=4):
        centers = [round(float(a), 3) for a in np.linspace(self.baseline_acc, 1.0, self.G)]
        acc_to_coef = {a: [] for a in centers}
        results, running = [], {}
        for r in self.prev_stage1:
            results.append(r)
            dl.insert_into_dict_(acc_to_coef, *r)
            self.log(f"stage1 (resumed) {r[3]} coef={r[1]:.2e} acc={r[0]:.3f} edges={r[2]}")
        n_sub = len(results)
        while True:
            while len(running) < concurrency and n_sub < self.max1:
                coef = INIT_COEFS[n_sub] if n_sub < 4 else dl.determine_coef(acc_to_coef, [c for c, _ in running.values()])
                if coef == "complete":
                    break
                if coef is None:
                    coef, _ = dl.determine_current_coef(results, 0.9)
                    if coef is None:
                        coef = INIT_COEFS[min(n_sub, len(INIT_COEFS) - 1)]
                name, fut = self.submit(1, coef)
                running[name] = (coef, fut)
                n_sub += 1
            if not running:
                break
            done = self._wait_any(running)
            for name in done:
                coef, fut = running.pop(name)
                r = fut.result()
                if r is None:
                    continue
                acc, ne = r
                results.append((acc, coef, ne, name))
                dl.insert_into_dict_(acc_to_coef, acc, coef, ne, name)
                self.log(f"stage1 {name} coef={coef:.2e} acc={acc:.3f} edges={ne}")
            if all(acc_to_coef[a] for a in acc_to_coef) and not running:
                break
        self.s1 = results
        ok = [r for r in results if r[0] >= 0.7]
        if not ok:
            self.log("WARNING: no stage-1 run reached acc>=0.7")
        elif min(r[2] for r in ok) > 50:
            self.log(f"NOTE: fewest edges at acc>=0.7 is {min(r[2] for r in ok)} (>50; original would abort)")
        return results

    def next_stage(self, stage, prev_results):
        # original: acc > baseline_acc. Relaxed so trivially-solvable tasks (unigram baseline acc ~1) still proceed.
        # (bug fixed 14:35: `acc >= min(baseline, 0.9)` admitted acc-0 runs as parents when baseline acc was 0)
        frontier = dl.pareto_frontier([r for r in prev_results if r[0] > self.baseline_acc or r[0] >= 0.9])
        # laptop budget (added 20:30): drop frontier points far denser than the sparsest good one (e.g. the unpruned
        # coef<0 run). On CPU, stage 2/3 from a ~300-1500-edge parent take 5-10 h. Cap = max(60, 4 x sparsest edges
        # among frontier runs with acc >= 0.9).
        good = [r[2] for r in frontier if r[0] >= 0.9]
        if good:
            cap = max(60, 4 * min(good))
            dropped = [r for r in frontier if r[2] > cap]
            frontier = [r for r in frontier if r[2] <= cap]
            if dropped:
                self.log(f"stage{stage}: skipping {len(dropped)} dense parent(s) > {cap} edges: {[(d[3], d[2]) for d in dropped]}")
        parents = dl.sample_frontier_existing(frontier, self.maxp)
        self.log(f"stage{stage}: {len(parents)} parents from frontier of {len(frontier)}")
        state = {p[3]: dict(prev_acc=p[0], thr=self.baseline_acc + 0.9 * (p[0] - self.baseline_acc), coef=p[1], res=[], n=0)
                 for p in parents}
        results, running = [], {}
        for acc, coef, ne, name, pname in self.prev_later.get(stage, []):
            if pname in state and state[pname]["n"] < self.tries:
                state[pname]["res"].append((acc, coef, ne, name))
                state[pname]["n"] += 1
                results.append((acc, coef, ne, name))
                self.log(f"stage{stage} (resumed) {name} <- {pname} coef={coef:.2e} acc={acc:.3f} edges={ne}")
        while True:
            for pname, st in state.items():
                if any(v[2] == pname for v in running.values()) or st["n"] >= self.tries:
                    continue
                if st["n"] == 0:
                    coef = st["coef"] if st["coef"] != 0 else 1e-4
                else:
                    coef, _ = dl.determine_current_coef(st["res"], st["thr"])
                name, fut = self.submit(stage, coef, parent=pname)
                running[name] = (coef, fut, pname)
                st["n"] += 1
            if not running:
                break
            done = self._wait_any(running)
            for name in done:
                coef, fut, pname = running.pop(name)
                r = fut.result()
                if r is None:
                    continue
                acc, ne = r
                state[pname]["res"].append((acc, coef, ne, name))
                results.append((acc, coef, ne, name))
                self.log(f"stage{stage} {name} <- {pname} coef={coef:.2e} acc={acc:.3f} edges={ne}")
        return results

    @staticmethod
    def _wait_any(running):
        from concurrent.futures import FIRST_COMPLETED, wait
        futs = {v[1]: k for k, v in running.items()}
        done, _ = wait(list(futs), return_when=FIRST_COMPLETED)
        return [futs[f] for f in done]

    def run(self):
        self.baseline()
        s1 = self.stage1()
        s2 = self.next_stage(2, s1)
        s3 = self.next_stage(3, s2)
        good = sorted([r for r in s3 if r[0] >= 0.9], key=lambda r: (r[2], -r[0]))
        summary = dict(model=self.model_name, baseline_acc=self.baseline_acc, baseline_kl=self.baseline_loss,
                       stage1=s1, stage2=s2, stage3=s3, chosen=good[0] if good else None)
        json.dump(summary, open(self.dir / "summary.json", "w"), indent=1)
        self.log("chosen", summary["chosen"])
        return summary
