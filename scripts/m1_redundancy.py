"""M1 phase 1: are S1's backup-group members copies of one variable, a chain, or complementary pieces?
usage: python scripts/m1_redundancy.py <model> [...]   -> runs/M1/<model>.json + printed table"""
import importlib.util, itertools, json, os, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("i5", ROOT / "scripts" / "i5_head_consistency.py")
i5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(i5)
from ibdecomp.path_relevance import PathRelevance  # noqa: E402
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("IB_THREADS", "4")))
N_IN = int(os.environ.get("M1_N", "3000"))


def out_of(R, n):
    if n.startswith("attn_output"):
        _, l, h = n.split("-"); return R.ho[int(l)][:, :, int(h)]
    return R.mlp[int(n[4:])]


def layer(n):
    return int(n.split("-")[1])


def r2(X, Y):
    """R^2 of the best affine map X -> Y (flattened over inputs x positions; per-position offsets via one-hot)"""
    B, T, d = X.shape
    P = torch.eye(T).expand(B, T, T)
    Xa = torch.cat([X, P], -1).reshape(B * T, -1); Ya = Y.reshape(B * T, -1)
    W = torch.linalg.lstsq(Xa, Ya).solution
    res = ((Ya - Xa @ W) ** 2).sum(); tot = ((Ya - Ya.mean(0)) ** 2).sum()
    return 1.0 if tot < 1e-12 else max(0.0, 1 - (res / tot).item())


def reads(R, a, b):
    """does b read a: is `a` a relevant first-order source of any of b's inputs (q / k / v for a head, input for an MLP)?"""
    if layer(a) > layer(b) or (layer(a) == layer(b) and not (b.startswith("mlp") and a.startswith("attn"))):
        return False
    if b.startswith("attn"):
        cons = [("head", layer(b), int(b.split("-")[2]), s) for s in "qkv"]
    else:
        cons = [("mlp", layer(b))]
    return any(R.check(c, [a])[0] for c in cons)


def att_tv(R, a, b):
    if not (a.startswith("attn") and b.startswith("attn") and layer(a) == layer(b)):
        return None
    l = layer(a)
    Aa, Ab = R.A[l][:, int(a.split("-")[2])], R.A[l][:, int(b.split("-")[2])]
    return round(0.5 * (Aa - Ab).abs().sum(-1).mean().item(), 3)


for name in sys.argv[1:]:
    t0 = time.perf_counter()
    _c = ROOT / "runs/V1" / name / "s1_cache.json"
    st = json.load(open(_c))["info"] if _c.exists() else json.load(open(ROOT / "runs/V1" / name / "structure.json"))
    groups = st["backup_groups"]
    c, sd, cfg, toks = i5.setup(name)
    toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(0))[:N_IN]]
    R = PathRelevance(sd, cfg, toks, n_donors=2)
    single = {n: R.check_nodes([n], early_exit=False)[1] for g in groups for n in g}
    rows = []
    for gi, g in enumerate(groups):
        joint_g = R.check_nodes(g, early_exit=False)[1]
        for a, b in itertools.combinations(g, 2):
            j = R.check_nodes([a, b], early_exit=False)[1]
            ra, rb = r2(out_of(R, a), out_of(R, b)), r2(out_of(R, b), out_of(R, a))
            chain = reads(R, a, b) or reads(R, b, a)
            redund = j - max(single[a], single[b])
            kind = ("chain" if chain else
                    "copy" if (j > R.delta and max(single[a], single[b]) <= R.delta and min(ra, rb) >= 0.9) else
                    "complementary")
            rows.append(dict(group=gi, a=a, b=b, swap_a=round(single[a], 4), swap_b=round(single[b], 4), swap_ab=round(j, 4),
                             redundancy=round(redund, 4), r2_a_to_b=round(ra, 3), r2_b_to_a=round(rb, 3), chain=chain,
                             att_tv=att_tv(R, a, b), kind=kind))
        rows.append(dict(group=gi, members=g, swap_group=round(joint_g, 4)))
    (ROOT / "runs/M1").mkdir(parents=True, exist_ok=True)
    json.dump(dict(model=name, groups=groups, pairs=rows, seconds=round(time.perf_counter() - t0, 1)),
              open(ROOT / "runs/M1" / f"{name}.json", "w"), indent=1)
    print(f"== {name}  ({round(time.perf_counter() - t0)} s)")
    for r in rows:
        if "members" in r:
            print(f"  group {r['group']} {r['members']}: joint swap {r['swap_group']}")
        else:
            print(f"  g{r['group']} {r['a']:16s} {r['b']:16s} swap A {r['swap_a']:.3f} B {r['swap_b']:.3f} AB {r['swap_ab']:.3f}"
                  f"  R2 {r['r2_a_to_b']:.2f}/{r['r2_b_to_a']:.2f}  chain {r['chain']!s:5s} attTV {r['att_tv']}  -> {r['kind']}")
    sys.stdout.flush()
