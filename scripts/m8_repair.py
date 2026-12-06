"""M8-R: greedy structure repair of the SELF-CONTAINED program under the M7 test suite (experiment_log M8-R).
Each round tries every single path addition (consumer:path) by running m8_selfcontained.py, keeps the one that passes
the most tests without breaking a passing test (ties: mean agreement), and stops when nothing raises the pass count.
usage: python scripts/m8_repair.py <model> <structure.json> [--table "0:pos,cnt0_2:cnt0_2"] [--add c:p ...] [--rounds 6] [--jobs 4]"""
import argparse, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("structure")
ap.add_argument("--table", action="append", default=[]); ap.add_argument("--add", action="append", default=[])
ap.add_argument("--rounds", type=int, default=6); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--n", type=int, default=1500); ap.add_argument("--top", type=int, default=12)
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]; PY = str(ROOT / ".venv/bin/python")
OUT = ROOT / "runs/M8" / a.model / "repair"; OUT.mkdir(parents=True, exist_ok=True)
TOL = 0.9


def score(adds, tag):
    cmd = [PY, str(ROOT / "scripts/m8_selfcontained.py"), a.model, a.structure, "--n", str(a.n), "--tag", f"_r{tag}"]
    for t in a.table:
        cmd += ["--mlp_table", t]
    for ad in adds:
        cmd += ["--add", ad]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    f = ROOT / "runs/M8" / a.model / f"selfcontained_r{tag}.json"
    if r.returncode or not f.exists():
        return None
    d = json.load(open(f)); f.unlink()
    return {k: v[0] for k, v in d["tests"].items()}


# candidate leaves: sources a consumer can read, by layer
cfg = json.load(open(a.structure))["config"]; L = len([k for k in cfg if k != "lm_head"]); H = len(cfg["0"]["q"])
src0 = ["wte", "wpe"]
src1 = src0 + ["mlp-0"] + [f"attn_output-0-{h}-{s}" for h in range(H) for s in src0]
cands = []
for l in range(L):
    srcs = src0 if l == 0 else src1
    for h in range(H):
        for s in "qk":
            cands += [f"{s}{l}.{h}:{p}" for p in srcs]
    cands += [f"mlp{l}:{p}" for p in srcs]
lm_srcs = src1 + [f"mlp-{l}" for l in range(1, L)] + [f"attn_output-{L - 1}-{h}-{p}" for h in range(H) for p in src1]
cands += [f"lm_head:{p}" for p in lm_srcs]


def present(c):
    con, p = c.split(":")
    if con == "lm_head":
        return p in cfg["lm_head"]
    if con.startswith("mlp"):
        return p in cfg[con[3:]]["mlp"]
    l_, h_ = con[1:].split("."); return p in cfg[l_][con[0]][h_]


adds = list(a.add); cur = score(adds, "base"); npass = lambda s: sum(v >= TOL for v in s.values())
log = [dict(step="initial", adds=list(adds), passing=npass(cur), failing={k: v for k, v in cur.items() if v < TOL})]
print(json.dumps(log[-1]), flush=True)
for rnd in range(a.rounds):
    todo = [c for c in cands if c not in adds and not present(c)]
    with ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(lambda ic: (ic[1], score(adds + [ic[1]], f"{rnd}_{ic[0]}")), enumerate(todo)))
    best = None
    for c, s in results:
        if s is None or any(cur[t] >= TOL and s[t] < TOL for t in cur):
            continue
        key = (npass(s), sum(s.values()) / len(s))
        if best is None or key > best[0]:
            best = (key, c, s)
    json.dump({c: s for c, s in results}, open(OUT / f"round{rnd}_singles.json", "w"), indent=0)
    if best is None or best[0][0] <= npass(cur):
        # pairs among the singles that raise the failing tests most (sum of gains on currently failing tests)
        failing = [t for t in cur if cur[t] < TOL]
        gain = sorted(((sum(s[t] - cur[t] for t in failing), c) for c, s in results if s is not None), reverse=True)[:a.top]
        print("top singles by gain on failing tests:", [(round(g, 3), c) for g, c in gain], flush=True)
        prs = [(gain[i][1], gain[j][1]) for i in range(len(gain)) for j in range(i + 1, len(gain))]
        with ThreadPoolExecutor(a.jobs) as ex:
            pres = list(ex.map(lambda ic: (ic[1], score(adds + list(ic[1]), f"{rnd}_p{ic[0]}")), enumerate(prs)))
        json.dump({" + ".join(c): s for c, s in pres}, open(OUT / f"round{rnd}_pairs.json", "w"), indent=0)
        best = None
        for c, s in pres:
            if s is None or any(cur[t] >= TOL and s[t] < TOL for t in cur):
                continue
            key = (npass(s), sum(s.values()) / len(s))
            if best is None or key > best[0]:
                best = (key, c, s)
        if best is None or best[0][0] <= npass(cur):
            log.append(dict(step="stop: no single addition or pair among the top singles raises the pass count", tried=len(todo), pairs=len(prs),
                            top=[(round(g, 3), c) for g, c in gain]))
            print(json.dumps(log[-1]), flush=True); break
        _, c, s = best; adds.extend(c)
        log.append(dict(step=f"add pair {c}", passing=npass(s), fixed=[t for t in s if s[t] >= TOL > cur[t]], failing={k: v for k, v in s.items() if v < TOL}))
        cur = s; print(json.dumps(log[-1]), flush=True); continue
    _, c, s = best; adds.append(c)
    log.append(dict(step=f"add {c}", passing=npass(s), fixed=[t for t in s if s[t] >= TOL > cur[t]], failing={k: v for k, v in s.items() if v < TOL}))
    cur = s; print(json.dumps(log[-1]), flush=True)
    json.dump(dict(model=a.model, tables=a.table, adds=adds, log=log), open(OUT / "repair.json", "w"), indent=1)
json.dump(dict(model=a.model, tables=a.table, adds=adds, log=log), open(OUT / "repair.json", "w"), indent=1)
print("FINAL adds", adds, "passing", npass(cur), "/", len(cur), flush=True)
