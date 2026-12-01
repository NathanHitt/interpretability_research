"""E016 parts A, B, D on head-level programs (original decompiler / single-swap / closure, from E011).
Program = the network with heads outside the program replaced by their mean output (as E010/E011). An intervention
swaps a SET of heads with their values on a donor input (one donor per intervention); in the program, only the swapped
heads that are in the program change. Agreement = same answer at every position (per input).
A. multi-swap: (i) all pairs of heads, 2 donor orders; (ii) N random sets of size k ~ U{1..all heads}, one random donor
   order each; agreement mean, 1st percentile over sets, share of sets with agreement >= 0.9 (Clopper-Pearson 99% lower
   bound), and agreement by k.
B. per-position: swap one program head at one position only.
D. per-class worst case: agreement under single swaps, broken down by output position (worst position reported).
usage: e016_robustness.py <model> [...]"""
import importlib.util, json, sys, time
from pathlib import Path
import torch
from scipy.stats import beta as betad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("i5", ROOT / "scripts" / "i5_head_consistency.py")
i5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(i5)
from ibdecomp.relevance import TLForward  # noqa: E402
torch.set_grad_enabled(False); torch.set_num_threads(4)
N_RANDOM, CHUNK = 400, 4096


def run(M, toks, keep, mean_out, clean, swaps=None, pos=None):
    """swaps: {(l,h): perm}; pos: if given, swap only at this position index. Heads outside keep -> mean."""
    out = []
    for i in range(0, toks.shape[0], CHUNK):
        idx = torch.arange(i, min(i + CHUNK, toks.shape[0]))
        x = M.embed(toks[idx])
        for l in range(M.L):
            ho = M.heads(l, x)
            for h in range(M.H):
                if (l, h) not in keep:
                    ho[:, :, h] = mean_out[l][:, :, h]
            for (sl, sh), perm in (swaps or {}).items():
                if sl == l and (sl, sh) in keep:
                    donor = clean[l][perm[idx]][:, :, sh]
                    if pos is None:
                        ho[:, :, sh] = donor
                    else:
                        ho[:, pos, sh] = donor[:, pos]
            x = M.finish_layer(l, x, ho)
        out.append(M.logits(x)[:, 1:].argmax(-1))
    return torch.cat(out)


def cp_lower(k, n, conf=0.99):
    return 0.0 if k == 0 else float(betad.ppf(1 - conf, k, n - k + 1))


def main(name):
    t0 = time.perf_counter()
    c, sd, cfg, toks = i5.setup(name)
    M = TLForward(sd, cfg); N = toks.shape[0]
    allh = sorted((l, h) for l in range(M.L) for h in range(M.H))
    clean = i5.clean_head_outputs(M, toks); mean_out = [o.mean(0, keepdim=True) for o in clean]
    progs = {k: {tuple(map(int, s[1:].split("H"))) for s in v["heads"]}
             for k, v in json.load(open(ROOT / "runs" / "E011" / f"closure_{name}.json"))["programs"].items()}
    g = torch.Generator().manual_seed(7)
    full = set(allh)
    net_base = run(M, toks, full, mean_out, clean)
    res = dict(model=name, inputs=N, heads=len(allh), programs={k: sorted(f"L{l}H{h}" for l, h in v) for k, v in progs.items()}, A={}, B={}, D={})
    prog_base = {k: run(M, toks, v, mean_out, clean) for k, v in progs.items()}
    # ---- A(i) all pairs
    pairs = [(a, b) for i_, a in enumerate(allh) for b in allh[i_ + 1:]]
    perms = [torch.randperm(N, generator=g) for _ in range(2)]
    pair_ag = {k: [] for k in progs}
    for a, b in pairs:
        for p in perms:
            net = run(M, toks, full, mean_out, clean, {a: p, b: p})
            for k, v in progs.items():
                pr = run(M, toks, v, mean_out, clean, {a: p, b: p}) if (a in v or b in v) else prog_base[k]
                pair_ag[k].append((pr == net).all(-1).float().mean().item())
    for k in progs:
        v = torch.tensor(pair_ag[k])
        res["A"].setdefault(k, {})["all_pairs"] = dict(n=len(v), mean=round(v.mean().item(), 4), worst=round(v.min().item(), 4),
                                                       share_ge_0_9=round((v >= 0.9).float().mean().item(), 4))
    # ---- A(ii) random sets
    rnd = {k: [] for k in progs}; ks = []
    for _ in range(N_RANDOM):
        kk = int(torch.randint(1, len(allh) + 1, (1,), generator=g)); ks.append(kk)
        sel = [allh[i_] for i_ in torch.randperm(len(allh), generator=g)[:kk].tolist()]
        p = torch.randperm(N, generator=g)
        net = run(M, toks, full, mean_out, clean, {hd: p for hd in sel})
        for k, v in progs.items():
            pr = run(M, toks, v, mean_out, clean, {hd: p for hd in sel}) if any(hd in v for hd in sel) else prog_base[k]
            rnd[k].append((pr == net).all(-1).float().mean().item())
    for k in progs:
        v = torch.tensor(rnd[k]); kt = torch.tensor(ks)
        passed = int((v >= 0.9).sum())
        by_k = {}
        for lo, hi in [(1, 1), (2, 3), (4, 6), (7, 10), (11, 16)]:
            m = (kt >= lo) & (kt <= hi)
            if m.any():
                by_k[f"{lo}-{hi}"] = round(v[m].mean().item(), 4)
        res["A"][k]["random_sets"] = dict(n=len(v), mean=round(v.mean().item(), 4), p01=round(v.quantile(0.01).item(), 4),
                                          share_sets_ge_0_9=round(passed / len(v), 4),
                                          share_sets_ge_0_9_lower99=round(cp_lower(passed, len(v)), 4), by_k=by_k)
    # ---- B per-position single swaps, D per-position worst case
    T = toks.shape[1]
    for k, v in progs.items():
        pos_ag, per_out_pos = [], torch.zeros(T - 1); cnt = 0
        for hd in sorted(v):
            p = perms[0]
            for q in range(T):
                net = run(M, toks, full, mean_out, clean, {hd: p}, pos=q)
                pr = run(M, toks, v, mean_out, clean, {hd: p}, pos=q)
                pos_ag.append((pr == net).all(-1).float().mean().item())
            net = run(M, toks, full, mean_out, clean, {hd: p}); pr = run(M, toks, v, mean_out, clean, {hd: p})
            per_out_pos += (pr == net).float().mean(0); cnt += 1
        res["B"][k] = dict(n=len(pos_ag), mean=round(sum(pos_ag) / max(len(pos_ag), 1), 4), worst=round(min(pos_ag), 4) if pos_ag else None)
        if cnt:
            po = per_out_pos / cnt
            res["D"][k] = dict(per_output_position=[round(x, 4) for x in po.tolist()], worst_position=int(po.argmin()), worst=round(po.min().item(), 4))
    res["seconds"] = round(time.perf_counter() - t0, 1)
    out = ROOT / "runs" / "E016"; out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"robust_{name}.json", "w"), indent=1)
    print(json.dumps({k: (v if k not in ("B", "D") else v) for k, v in res.items() if k != "programs"}), flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        main(nm)
