"""M3: read rank of every (reader, path) in a structure. usage: python scripts/m3_readrank.py <model>[:<structure.json>] ..."""
import importlib.util, json, os, sys, time
from collections import Counter
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("i5", ROOT / "scripts" / "i5_head_consistency.py")
i5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(i5)
from ibdecomp.path_relevance import PathRelevance  # noqa: E402
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("IB_THREADS", "4")))
N_IN = int(os.environ.get("M3_N", "1000"))


def readers(cfg):
    out = [(("lm_head",), cfg["lm_head"])]
    for l in sorted(k for k in cfg if k != "lm_head"):
        if cfg[l]["mlp"]:
            out.append((("mlp", int(l)), cfg[l]["mlp"]))
        for s in "qkv":
            for h, ps in cfg[l][s].items():
                if ps:
                    out.append(((s, int(l), int(h)), ps))
    return out


def read_matrix(sd, con, out_cols):
    if con[0] == "lm_head":
        W = sd["unembed.W_U"][:, out_cols]; return W - W.mean(1, keepdim=True)
    if con[0] == "mlp":
        return sd[f"blocks.{con[1]}.mlp.W_in"]
    return sd[f"blocks.{con[1]}.attn.W_{con[0].upper()}"][con[2]]


def ranks(Y):
    """Y: (n, r) centred projected contributions -> (variance, r90, r99)"""
    s = torch.linalg.svdvals(Y) ** 2; tot = s.sum()
    if tot <= 0:
        return 0.0, 0, 0
    c = torch.cumsum(s, 0) / tot
    return tot.item(), int((c < 0.9).sum().item()) + 1, int((c < 0.99).sum().item()) + 1


for arg in sys.argv[1:]:
    t0 = time.perf_counter()
    name, _, sf = arg.partition(":")
    sf = (ROOT / sf) if sf else ROOT / "runs/V1" / name / "structure.json"
    st = json.load(open(sf)); cfg = {(int(k) if k != "lm_head" else k): v for k, v in st["config"].items()}
    c, sd, cfgm, toks = i5.setup(name)
    toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(3))[:N_IN]]
    R = PathRelevance(sd, cfgm, toks, const_test=False)
    idx = torch.arange(R.N)
    out_cols = sorted(set(R.base.flatten().tolist()) | set(R.M.logits(R.final)[:, 1:].topk(2, -1).indices.flatten().tolist()))
    rows = []
    for con, paths in readers(cfg):
        W = read_matrix(sd, con, out_cols)
        full = sum((R.comp(p, idx) for p in paths), torch.zeros(1))
        full = (full - full.mean((0, 1), keepdim=True)).reshape(-1, W.shape[0]) @ W
        totvar = (full ** 2).sum().item() + 1e-12
        for p in paths:
            v = R.comp(p, idx); v = (v - v.mean((0, 1), keepdim=True)).reshape(-1, W.shape[0]) @ W
            var, r90, r99 = ranks(v)
            share = var / totvar
            rows.append(dict(reader=str(con), path=p, share=round(share, 4), r90=r90 if share >= 0.01 else 0,
                             r99=r99 if share >= 0.01 else 0, max_rank=min(W.shape)))
    hist90, hist99 = Counter(r["r90"] for r in rows), Counter(r["r99"] for r in rows)
    summ = dict(model=name, structure=str(sf), n=len(rows), r90=dict(sorted(hist90.items())),
                r99=dict(sorted(hist99.items())), seconds=round(time.perf_counter() - t0, 1))
    (ROOT / "runs/M3").mkdir(parents=True, exist_ok=True)
    tag = name + ("" if sf.parent.name == name and sf.parent.parent.name == "V1" else "_" + sf.parent.parent.name)
    json.dump(dict(summ, rows=rows), open(ROOT / "runs/M3" / f"{tag}.json", "w"), indent=1)
    print("SUMMARY", json.dumps(summ), flush=True)
