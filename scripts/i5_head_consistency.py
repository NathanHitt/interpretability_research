"""E010 / I5 level A: does perturbing a (head-level) program predict perturbing the real network?

A program = a set of heads. Program model = the real network where every head NOT in the set is replaced by its mean
output over the domain (per position); heads in the set run normally.
Interventions (one per head h of the network, for every head): SWAP (h's output := its output on a donor input; 3 donor
permutations) and ABLATE (h's output := its mean). Applied identically to the network and to the program; if h is not
in the program, the program predicts no change (its own clean answer).
Metric: agreement = share of (input, donor) pairs where program and network give the same answer at every position.
Programs compared: ORIGINAL (heads kept by the original decompiler's chosen program) vs OURS (heads relevant at
tolerance delta by exact single-swap relevance, src/ibdecomp/relevance.py).
usage: python scripts/i5_head_consistency.py <model> [...]   models: 24pa50 24pc50 24 13 14 7 19 19n 103 2
"""
import itertools
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ibdecomp.cases import HF_DIR, load_case  # noqa: E402
from ibdecomp.groundtruth import pruned_nodes  # noqa: E402
from ibdecomp.relevance import TLForward, head_relevance  # noqa: E402

torch.set_num_threads(3)
DELTA, N_DONORS = 0.01, 3
ORIG_RUNS = {"24pa50": ("E004", "ib24pa-"), "24pc50": ("E004", "ib24pc-"), "24": ("E002", "ib24-"), "13": ("E002", "ib13-"),
             "14": ("E002", "ib14-"), "7": ("E002", "ib7-"), "19": ("E002", "ib19-"), "19n": ("E002", "ib19n-"),
             "103": ("E002", "ib103-"), "2": ("E002", "ib2-")}


def original_heads(name):
    exp_id, prefix = ORIG_RUNS[name]
    d = next((ROOT / "runs" / exp_id).glob(prefix + "*"))
    chosen = json.load(open(d / "summary.json"))["chosen"]
    cfg = json.load(open(d / chosen[3] / "output.json"))["result_patching_config_global_iteration_2"]
    return sorted(map(tuple, pruned_nodes(cfg)["heads"])), f"{exp_id}/{d.name}/{chosen[3]}"


def setup(name):
    cid = "24" if name.startswith("24p") else name.rstrip("n")
    c = load_case(cid)
    sd, cfg = c.load_ll()
    if name.startswith("24p"):
        sd = torch.load(HF_DIR / "planted" / name / "ll_model.pth", map_location="cpu", weights_only=True)
    if len(c.vocab) ** c.n_tokens <= 20_000:
        xs = [list(x) for x in itertools.product(c.vocab, repeat=c.n_tokens)]
    else:
        rng = random.Random(0)
        xs = [c.sample_input(rng) for _ in range(20_000)]
    toks = torch.tensor([[c.token_map.index("BOS")] + [c.token_map.index(v) for v in x] for x in xs])
    return c, sd, cfg, toks


@torch.no_grad()
def answers(M, toks, keep, mean_out, override=None, chunk=4096):
    """Run with heads outside `keep` replaced by their mean; override = (l, h, mode, donor_perm, clean_head_out)."""
    preds = []
    N = toks.shape[0]
    for i in range(0, N, chunk):
        idx = torch.arange(i, min(i + chunk, N))
        x = M.embed(toks[idx])
        for l in range(M.L):
            ho = M.heads(l, x)
            for h in range(M.H):
                if (l, h) not in keep:
                    ho[:, :, h] = mean_out[l][:, :, h]
            if override is not None and override[0] == l:
                _, h, mode, perm, clean = override
                if (l, h) in keep:  # intervene only if the head is part of this model's computation
                    ho[:, :, h] = mean_out[l][:, :, h] if mode == "ablate" else clean[l][perm[idx]][:, :, h]
            x = M.finish_layer(l, x, ho)
        preds.append(M.logits(x)[:, 1:].argmax(-1))
    return torch.cat(preds)


@torch.no_grad()
def clean_head_outputs(M, toks):
    outs = [[] for _ in range(M.L)]
    for i in range(0, toks.shape[0], 4096):
        x = M.embed(toks[i:i + 4096])
        for l in range(M.L):
            ho = M.heads(l, x)
            outs[l].append(ho)
            x = M.finish_layer(l, x, ho)
    return [torch.cat(o) for o in outs]


def main(name):
    c, sd, cfg, toks = setup(name)
    M = TLForward(sd, cfg)
    N = toks.shape[0]
    all_heads = {(l, h) for l in range(M.L) for h in range(M.H)}
    clean = clean_head_outputs(M, toks)
    mean_out = [o.mean(0, keepdim=True) for o in clean]
    g = torch.Generator().manual_seed(1)
    perms = [torch.randperm(N, generator=g) for _ in range(N_DONORS)]
    orig, orig_src = original_heads(name)
    rel, _ = head_relevance(sd, cfg, toks, delta=DELTA, n_donors=5)
    ours = sorted(hd for hd, r in rel.items() if r["relevant"])
    programs = {"original": set(orig), "ours": set(ours)}
    net_clean = answers(M, toks, all_heads, mean_out)
    prog_clean = {k: answers(M, toks, v, mean_out) for k, v in programs.items()}
    res = dict(model=name, task=c.description, inputs=N, delta=DELTA, donors=N_DONORS, original_source=orig_src,
               heads={k: [f"L{l}H{h}" for l, h in sorted(v)] for k, v in programs.items()},
               no_intervention_agreement={k: round((prog_clean[k] == net_clean).all(-1).float().mean().item(), 4) for k in programs},
               per_intervention={})
    for (l, h) in sorted(all_heads):
        for mode in ("swap", "ablate"):
            perm_list = perms if mode == "swap" else [None]
            row = {}
            net_preds = [answers(M, toks, all_heads, mean_out, (l, h, mode, p, clean)) for p in perm_list]
            net_change = float(torch.stack([(np_ != net_clean).any(-1) for np_ in net_preds]).float().mean())
            for k, keep in programs.items():
                agree = []
                for p, np_ in zip(perm_list, net_preds):
                    pp = answers(M, toks, keep, mean_out, (l, h, mode, p, clean)) if (l, h) in keep else prog_clean[k]
                    agree.append((pp == np_).all(-1).float().mean().item())
                row[k] = round(sum(agree) / len(agree), 4)
            row["network_change"] = round(net_change, 4)
            res["per_intervention"][f"{mode} L{l}H{h}"] = row
    for k in programs:
        vals = [v[k] for v in res["per_intervention"].values()]
        res[f"{k}_mean_agreement"] = round(sum(vals) / len(vals), 4)
        res[f"{k}_worst_agreement"] = min(vals)
        res[f"{k}_worst_intervention"] = min(res["per_intervention"], key=lambda key: res["per_intervention"][key][k])
    out = ROOT / "runs" / "E010"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"i5_head_{name}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_intervention"}), flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        main(nm)
