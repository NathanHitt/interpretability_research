"""Decompiler v1b, end to end: S1 relevance -> S2 structure -> stage-3 fit (decompile_v1.py)
-> S3' intervention-aware output fit + ceiling diagnosis (v1_interv_fit.py, LPG mode).
Each failing test is labelled: refittable (ceiling >= TOL) or missing information (ceiling < TOL -> repair / scope).
usage: IB_DECOMPILER=prims python scripts/decompile_v1b.py <model> [<model> ...]
Writes runs/V1/<model>/{structure.json, fit/, quick_check.json, iit_fit.json, v1b.log}."""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")
env = dict(os.environ, IB_DECOMPILER=os.environ.get("IB_DECOMPILER", "prims"))

for name in sys.argv[1:]:
    t0 = time.perf_counter()
    out = Path(os.environ["V1_OUT"]) if os.environ.get("V1_OUT") else ROOT / "runs" / "V1" / name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "v1b.log", "a")
    if not (out / "fit" / "output.json").exists():
        r = subprocess.run([PY, str(ROOT / "scripts" / "decompile_v1.py"), name], cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode == 3:
            st = json.load(open(out / "structure.json"))
            print(json.dumps(dict(model=name, size_paths=st.get("size"), precheck=st.get("precheck_agreement"),
                                  result="PRE-CHECK FAILED: structure insufficient with constant stand-ins; stage 3 skipped",
                                  seconds=round(time.perf_counter() - t0, 1))), flush=True); continue
        if r.returncode != 0:
            print(name, "S1-S2/stage-3 FAILED (see", out / "v1b.log", ")", flush=True); continue
    r = subprocess.run([PY, str(ROOT / "scripts" / "v1_interv_fit.py"), name], cwd=str(ROOT),
                       env=dict(env, LPG="1", SCALES="0"), stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print(name, "S3' FAILED (see", out / "v1b.log", ")", flush=True); continue
    res = json.load(open(out / "iit_fit.json"))
    st = json.load(open(out / "structure.json"))
    T = res["tests"]
    fails = {t: v for t, v in T.items() if v["after"] < res["tol"]}
    print(json.dumps(dict(model=name, size_paths=st.get("size"), precheck=st.get("precheck_agreement"), weights=res["weights"],
                          passing=f"{res['passing_after']}/{res['n_tests']}",
                          passing_fitted=f"{sum(v['after'] >= res['tol'] for v in T.values() if v['fitted'])}/{sum(v['fitted'] for v in T.values())}",
                          failing={t: dict(before=v["before"], after=v["after"], ceiling=v.get("ceiling"), diagnosis=v.get("diagnosis"))
                                   for t, v in fails.items()},
                          seconds=round(time.perf_counter() - t0, 1))), flush=True)
