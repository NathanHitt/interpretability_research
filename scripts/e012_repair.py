"""E012c: are the program's spurious heads (in the program, but swapping them changes < delta of the network's
answers) harmful? Replace every spurious head's program activations by their mean over inputs (a constant), then
re-run the level-B test (clean agreement; every network head swapped, 2 donors). usage: e012_repair.py <model> ..."""
import importlib.util, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); argv = sys.argv[1:]; sys.argv = sys.argv[:1]; spec.loader.exec_module(lb); i5 = lb.i5
torch.set_grad_enabled(False)
DELTA, CH = 0.01, 2048

def run(name):
    prev = json.load(open(ROOT / "runs" / "E012" / f"levelB_{name}.json"))
    spurious = [k for k, v in prev["per_head"].items() if v["in_program"] and v["network_change"] < DELTA]
    sp = [(int(k[1:].split("H")[0]), int(k.split("H")[1])) for k in spurious]
    c, sd, cfg, toks = i5.setup(name); M = lb.TLForward(sd, cfg); N = toks.shape[0]
    hooked, oa, meta, src = lb.load_program(name); P = lb.ProgramRunner(hooked, oa, meta)
    allh = sorted((l, h) for l in range(M.L) for h in range(M.H))
    clean = i5.clean_head_outputs(M, toks); mean_out = [o.mean(0, keepdim=True) for o in clean]
    net_clean = i5.answers(M, toks, set(allh), mean_out)
    sums, n = {}, 0
    for i in range(0, N, CH):
        _, rec = P.answers(toks[i:i + CH], record=True)
        for k, v in rec.items():
            if any(k.startswith(f"attn_output-{l}-{h}-") for l, h in sp):
                sums[k] = sums.get(k, 0) + v.sum(0, keepdim=True)
        n += min(CH, N - i)
    const = {k: v / n for k, v in sums.items()}
    base = [(l, h, const) for l, h in sp]
    def prog(tk, extra=None):
        return P.answers(tk, patch=base + ([extra] if extra else []))[0]
    prog_clean = torch.cat([prog(toks[i:i + CH]) for i in range(0, N, CH)])
    g = torch.Generator().manual_seed(1); perms = [torch.randperm(N, generator=g) for _ in range(2)]
    used = {(int(k[1:].split("H")[0]), int(k.split("H")[1])) for k in prev["program_heads"]} - set(sp)
    per = {}
    for (l, h) in allh:
        ag = []
        for p in perms:
            net = i5.answers(M, toks, set(allh), mean_out, (l, h, "swap", p, clean))
            if (l, h) in used:
                outs = []
                for i in range(0, N, CH):
                    idx = torch.arange(i, min(i + CH, N))
                    _, donor = P.answers(toks[p[idx]], record=True, patch=base)
                    outs.append(prog(toks[idx], (l, h, donor)))
                pr = torch.cat(outs)
            else:
                pr = prog_clean
            ag.append((pr == net).all(-1).float().mean().item())
        per[f"L{l}H{h}"] = round(sum(ag) / 2, 4)
    res = dict(model=name, spurious_heads=spurious, before=dict(clean=prev["clean_agreement"], swap_mean=prev["swap_mean"], swap_worst=prev["swap_worst"]),
               after=dict(clean=round((prog_clean == net_clean).all(-1).float().mean().item(), 4), swap_mean=round(sum(per.values()) / len(per), 4),
                          swap_worst=min(per.values()), worst_head=min(per, key=per.get)), per_head_after=per)
    json.dump(res, open(ROOT / "runs" / "E012" / f"repair_{name}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_head_after"}), flush=True)

for nm in argv:
    run(nm)
