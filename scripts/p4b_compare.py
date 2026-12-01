"""P4: original vs extended (stage-1) primitive library on our decompilations: named / numeric interactions, code lines,
acc_match after primitives, and which new primitives were used."""
import json, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def stats(exp):
    cf = sorted((exp / "attention_primitives" / "configs").glob("*.json"))
    if not cf:
        return None
    P = json.load(open(cf[0]))
    named, numeric, none, used = 0, 0, 0, []
    items = []
    for l, v in P["primitives"].items():
        if l == "lm_head":
            items += [("lm_head", it) for it in v]
        else:
            for h, d in v.items():
                items += [(f"L{l}H{h}", it) for it in d["qk_interactions"] + d["k_interactions"]]
    for where, it in items:
        if it.get("predefined_primitive"):
            named += 1; used.append(f"{where}:{it['predefined_primitive']}" + (f"+{it['predefined_special_primitive']}" if it.get("predefined_special_primitive") else ""))
        elif "replacement_matrix" in it:
            numeric += 1
        else:
            none += 1
    code = (exp / "drasp_code.txt").read_text().strip().splitlines() if (exp / "drasp_code.txt").exists() else []
    return dict(named=named, numeric=numeric, unreplaced=none, acc_match_after=round(P["acc_match"]["after"], 4),
                code_lines=len([c for c in code if c[:1].isdigit()]), used=used)
out = {}
for d in sorted(glob.glob(str(ROOT / "runs" / "P4b" / "ib*"))):
    d = Path(d); exp_new = next(d.glob("exp*")); m = d.name.split("-")[0]
    exp_old = ROOT / "runs" / "E002" / d.name / exp_new.name
    out[m] = dict(original=stats(exp_old), extended=stats(exp_new))
    print(m, "\n  original:", {k: v for k, v in (out[m]["original"] or {}).items() if k != "used"},
          "\n  extended:", {k: v for k, v in (out[m]["extended"] or {}).items() if k != "used"},
          "\n  new primitives used:", [u for u in (out[m]["extended"] or {}).get("used", []) if u not in (out[m]["original"] or {}).get("used", [])])
json.dump(out, open(ROOT / "notes" / "primitives" / "results" / "P4b_compare.json", "w"), indent=1)
