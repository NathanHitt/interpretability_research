"""Post-process the chosen stage-3 run of every series in runs/<exp_id>/ and write a markdown report.

usage: python scripts/collect.py <exp_id> [--workers 6]
For each series with summary.json: runs postprocess.py on the chosen exp (sparsest stage-3 run with acc>=0.9),
compares surviving heads/MLPs to the InterpBench ground-truth circuit, and writes runs/<exp_id>/report.md + results.json.
"""
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ibdecomp.cases import load_case, program_source  # noqa: E402
from ibdecomp.groundtruth import compare  # noqa: E402

exp_id = sys.argv[1]
workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
base = ROOT / "runs" / exp_id
PY = str(ROOT / ".venv" / "bin" / "python")


def get_program_text(cid):
    src = program_source(cid)
    m = re.search(r"def get_program\(self\).*?return (.*?)\n", src, re.S)
    return src


def one(series: Path):
    s = json.load(open(series / "summary.json"))
    cid = re.match(r"ib(\d+)[a-z]*-", series.name).group(1)
    c = load_case(cid)
    row = dict(case=cid, model=series.name, desc=c.description, causal=c.causal,
               baseline_acc=s["baseline_acc"], n_runs=len(s["stage1"]) + len(s["stage2"]) + len(s["stage3"]))
    best1 = min([r for r in s["stage1"] if r[0] >= 0.9], key=lambda r: r[2], default=None)
    row["stage1_min_edges_at_0.9"] = best1[2] if best1 else None
    row["stage3_best_acc"] = max([r[0] for r in s["stage3"]], default=None)
    if not s["chosen"]:
        row["status"] = "no stage-3 run with acc>=0.9"
        return row
    acc, coef, edges, exp = s["chosen"]
    row.update(chosen_exp=exp, chosen_acc=acc, chosen_edges=edges)
    d = series / exp
    p = subprocess.run([PY, str(ROOT / "scripts" / "postprocess.py"), str(d)], capture_output=True, text=True,
                       env={"OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"})
    if p.returncode != 0:
        row["status"] = "postprocess failed"
        row["err"] = p.stderr[-1500:]
    else:
        row["status"] = "ok"
    for fn in ("drasp_code.txt", "drasp_code_noprims.txt"):
        if (d / fn).exists():
            row[fn.replace(".txt", "")] = (d / fn).read_text()
    if (d / "drasp_code.txt").exists():
        code = row["drasp_code"]
        n_lines = len(re.findall(r"^\d+\. ", code, re.M))
        row["loc"] = n_lines
        row["n_nonprimitive"] = len(re.findall(r"circled|element_wise_op|not_converted|mlp\(|None\(", code))
    pj = sorted((d / "attention_primitives" / "configs").glob("*.json")) if (d / "attention_primitives" / "configs").exists() else []
    if pj:
        P = json.load(open(pj[0]))
        row["acc_after_primitives"] = P.get("accuracy", {}).get("after") if isinstance(P.get("accuracy"), dict) else P.get("accuracy")
        row["acc_match_after_primitives"] = P.get("acc_match")
    cfg = json.load(open(d / "output.json"))["result_patching_config_global_iteration_2"]
    row["circuit"] = compare(cid, cfg)
    return row


series = sorted([p for p in base.iterdir() if (p / "summary.json").exists()], key=lambda p: int(re.match(r"ib(\d+)", p.name).group(1)))
with ThreadPoolExecutor(workers) as ex:
    rows = list(ex.map(one, series))
json.dump(rows, open(base / "results.json", "w"), indent=1)

L = [f"# {exp_id} — decompilation of InterpBench SIIT models\n",
     "| case | task | dir | unigram acc | stage1 edges@0.9 | stage3 edges | match acc | LoC | non-prim ops | GT heads | kept heads | head FP | head FN |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    ci = r.get("circuit", {})
    L.append(f"| {r['case']} | {r['desc'][:45]} | {'causal' if r['causal'] else 'bidir'} | {r['baseline_acc']:.2f} | {r['stage1_min_edges_at_0.9']} | "
             f"{r.get('chosen_edges', '-')} | {r.get('chosen_acc', r.get('stage3_best_acc'))} | {r.get('loc', '-')} | {r.get('n_nonprimitive', '-')} | "
             f"{ci.get('gt', {}).get('heads', '-')} | {ci.get('pruned', {}).get('heads', '-')} | {ci.get('heads_fp', '-')} | {ci.get('heads_fn', '-')} |")
for r in rows:
    L.append(f"\n## case {r['case']}: {r['desc']}  ({r['status']})\n")
    if "drasp_code" in r:
        L.append("D-RASP (with primitives):\n```\n" + r["drasp_code"] + "```")
    elif "drasp_code_noprims" in r:
        L.append("D-RASP (no primitives):\n```\n" + r["drasp_code_noprims"] + "```")
    if "err" in r:
        L.append("```\n" + r["err"] + "\n```")
(base / "report.md").write_text("\n".join(L) + "\n")
print("\n".join(L[:len(rows) + 3]))
