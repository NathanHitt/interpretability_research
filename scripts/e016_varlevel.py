"""E016-A2: multi-interventions at the program level (head-level programs of E011). Variables = program heads; random
subsets of program heads swapped jointly (one donor per set) in program and network; heads outside the program untouched
(mean in the program as before, real in the network). usage: e016_varlevel.py <model> [...]"""
import importlib.util, json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rb", ROOT / "scripts" / "e016_robustness.py")
rb = importlib.util.module_from_spec(spec); argv = sys.argv[1:]; sys.argv = sys.argv[:1]; spec.loader.exec_module(rb)
torch.set_grad_enabled(False)
N_RANDOM = 400


def main(name):
    t0 = time.perf_counter()
    c, sd, cfg, toks = rb.i5.setup(name)
    M = rb.TLForward(sd, cfg); N = toks.shape[0]
    allh = sorted((l, h) for l in range(M.L) for h in range(M.H))
    clean = rb.i5.clean_head_outputs(M, toks); mean_out = [o.mean(0, keepdim=True) for o in clean]
    progs = {k: sorted(tuple(map(int, s[1:].split("H"))) for s in v["heads"])
             for k, v in json.load(open(ROOT / "runs" / "E011" / f"closure_{name}.json"))["programs"].items()}
    full = set(allh); g = torch.Generator().manual_seed(11)
    res = dict(model=name, inputs=N, programs={k: [f"L{l}H{h}" for l, h in v] for k, v in progs.items()}, A2={})
    for k, prog in progs.items():
        keep = set(prog)
        pairs = [(a, b) for i_, a in enumerate(prog) for b in prog[i_ + 1:]]
        pag = []
        for a, b in pairs:
            for _ in range(2):
                p = torch.randperm(N, generator=g)
                net = rb.run(M, toks, full, mean_out, clean, {a: p, b: p})
                pr = rb.run(M, toks, keep, mean_out, clean, {a: p, b: p})
                pag.append((pr == net).all(-1).float().mean().item())
        rag, ks = [], []
        per_k = max(1, N_RANDOM // len(prog))  # stratified: equal number of sets per size k (Nathan, 2026-12-01)
        for kk in [k_ for k_ in range(1, len(prog) + 1) for _ in range(per_k)]:
            ks.append(kk)
            sel = [prog[i_] for i_ in torch.randperm(len(prog), generator=g)[:kk].tolist()]
            p = torch.randperm(N, generator=g)
            net = rb.run(M, toks, full, mean_out, clean, {hd: p for hd in sel})
            pr = rb.run(M, toks, keep, mean_out, clean, {hd: p for hd in sel})
            rag.append((pr == net).all(-1).float().mean().item())
        v = torch.tensor(rag); kt = torch.tensor(ks); passed = int((v >= 0.9).sum())
        by_k = {}
        for x in kt.unique():
            vx = v[kt == x]; px = int((vx >= 0.9).sum())
            by_k[int(x)] = dict(n=len(vx), mean=round(vx.mean().item(), 4), worst=round(vx.min().item(), 4),
                                share_ge_0_9=round(px / len(vx), 4), share_ge_0_9_lower99=round(rb.cp_lower(px, len(vx)), 4))
        res["A2"][k] = dict(n_program_heads=len(prog),
                            all_pairs=dict(n=len(pag), mean=round(sum(pag) / len(pag), 4) if pag else None, worst=round(min(pag), 4) if pag else None),
                            random_subsets=dict(n=len(v), mean=round(v.mean().item(), 4), p01=round(v.quantile(0.01).item(), 4),
                                                share_ge_0_9=round(passed / len(v), 4), share_ge_0_9_lower99=round(rb.cp_lower(passed, len(v)), 4),
                                                by_k=by_k))
        print(name, k, json.dumps(res["A2"][k]), flush=True)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    json.dump(res, open(ROOT / "runs" / "E016" / f"varlevel_{name}.json", "w"), indent=1)


if __name__ == "__main__":
    for nm in argv:
        main(nm)
