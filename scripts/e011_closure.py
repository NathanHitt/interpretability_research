"""E011 / I5: build head-level programs by CLOSURE and re-test intervention consistency.

Construction (heads outside the program are replaced by their mean output, as in E010):
  0. start: S = heads relevant at delta by exact single swaps (relevance.py).
  1. joint check (G1): while clean agreement(program, network) < 1 - eps: add the dropped head that raises it most.
  2. context closure (G2/G3 for single program interventions): while some kept head k has swap-agreement
     (program vs network under swapping k, 3 donors) < 1 - eps: add the dropped head that raises the worst such
     agreement most; recheck 1 and 2.
  3. minimality (G4): try removing each kept head (least relevant first); remove if all checks still pass.
Then the full E010 test (every head: swap + ablate) on the closure program; compared with ORIGINAL and E010's OURS.
usage: python scripts/e011_closure.py <model> [...]
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("i5", ROOT / "scripts" / "i5_head_consistency.py")
i5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(i5)
from ibdecomp.relevance import TLForward, head_relevance  # noqa: E402

DELTA, EPS, N_DONORS = 0.01, 0.01, 3


def run(name):
    t0 = time.perf_counter()
    c, sd, cfg, toks = i5.setup(name)
    M = TLForward(sd, cfg)
    N = toks.shape[0]
    allh = sorted((l, h) for l in range(M.L) for h in range(M.H))
    clean = i5.clean_head_outputs(M, toks)
    mean_out = [o.mean(0, keepdim=True) for o in clean]
    g = torch.Generator().manual_seed(1)
    perms = [torch.randperm(N, generator=g) for _ in range(N_DONORS)]
    net_clean = i5.answers(M, toks, set(allh), mean_out)
    net_swap = {k: [i5.answers(M, toks, set(allh), mean_out, (k[0], k[1], "swap", p, clean)) for p in perms] for k in allh}

    def clean_agree(S):
        return (i5.answers(M, toks, S, mean_out) == net_clean).all(-1).float().mean().item()

    def swap_agree(S, k):
        return sum((i5.answers(M, toks, S, mean_out, (k[0], k[1], "swap", p, clean)) == ns).all(-1).float().mean().item()
                   for p, ns in zip(perms, net_swap[k])) / len(perms)

    def worst_swap(S):
        vals = {k: swap_agree(S, k) for k in S}
        return (min(vals.values()), min(vals, key=vals.get)) if vals else (1.0, None)

    rel, _ = head_relevance(sd, cfg, toks, delta=DELTA, n_donors=5)
    S = {hd for hd, r in rel.items() if r["relevant"]}
    start = sorted(S)
    log = []
    changed = True
    while changed:
        changed = False
        ca = clean_agree(S)
        if ca < 1 - EPS and len(S) < len(allh):
            best = max((hd for hd in allh if hd not in S), key=lambda hd: clean_agree(S | {hd}))
            S.add(best); changed = True
            log.append(f"joint: clean {ca:.4f} -> add L{best[0]}H{best[1]}")
            continue
        ws, wk = worst_swap(S)
        if ws < 1 - EPS and len(S) < len(allh):
            best = max((hd for hd in allh if hd not in S), key=lambda hd: swap_agree(S | {hd}, wk))
            new = swap_agree(S | {best}, wk)
            if new <= ws + 1e-9:
                log.append(f"context: swap L{wk[0]}H{wk[1]} at {ws:.4f}, no single head improves it — stop")
                break
            S.add(best); changed = True
            log.append(f"context: swap L{wk[0]}H{wk[1]} {ws:.4f} -> add L{best[0]}H{best[1]} ({new:.4f})")
    # minimality pass
    for hd in sorted(S, key=lambda h_: rel[h_]["change_frac_lower_bound"]):
        T = S - {hd}
        if T and clean_agree(T) >= 1 - EPS and worst_swap(T)[0] >= 1 - EPS:
            S = T
            log.append(f"minimality: removed L{hd[0]}H{hd[1]}")
    closure = sorted(S)

    # full E010-style evaluation of original / single-swap (E010 ours) / closure
    orig, src = i5.original_heads(name)
    programs = {"original": set(orig), "single_swap": set(start), "closure": set(closure)}
    prog_clean = {k: i5.answers(M, toks, v, mean_out) for k, v in programs.items()}
    stats = {}
    for k, keep in programs.items():
        sw, ab = [], []
        for hd in allh:
            sw.append(swap_agree(keep, hd) if hd in keep else
                      sum((prog_clean[k] == ns).all(-1).float().mean().item() for ns in net_swap[hd]) / len(perms))
            net_ab = i5.answers(M, toks, set(allh), mean_out, (hd[0], hd[1], "ablate", None, clean))
            pa = i5.answers(M, toks, keep, mean_out, (hd[0], hd[1], "ablate", None, clean)) if hd in keep else prog_clean[k]
            ab.append((pa == net_ab).all(-1).float().mean().item())
        stats[k] = dict(heads=[f"L{l}H{h}" for l, h in sorted(keep)], n_heads=len(keep),
                        clean=round((prog_clean[k] == net_clean).all(-1).float().mean().item(), 4),
                        swap_mean=round(sum(sw) / len(sw), 4), swap_worst=round(min(sw), 4),
                        ablate_mean=round(sum(ab) / len(ab), 4), ablate_worst=round(min(ab), 4))
    res = dict(model=name, task=c.description, inputs=N, delta=DELTA, eps=EPS, total_heads=len(allh),
               original_source=src, construction_log=log, programs=stats, seconds=round(time.perf_counter() - t0, 1))
    out = ROOT / "runs" / "E011"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"closure_{name}.json", "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
