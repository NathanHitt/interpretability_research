"""M2: intervention-aware constant folding of a V1 structure (option 1 of Q37). See experiment_log M2.
usage: python scripts/m2_fold.py <model> [...] -> runs/M2/<model>/{structure.json (folded config), fold.json}"""
import copy, importlib.util, json, os, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
_argv = sys.argv; sys.argv = [sys.argv[0], "x"]
spec = importlib.util.spec_from_file_location("rv", ROOT / "scripts" / "repair_v1.py")
rv = importlib.util.module_from_spec(spec); spec.loader.exec_module(rv)
sys.argv = _argv
from ibdecomp.path_relevance import PathRelevance  # noqa: E402
from ibdecomp.restricted import Restricted  # noqa: E402
from ibdecomp import construct  # noqa: E402
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("IB_THREADS", "4")))
TOL, EPS, N_IN = 0.9, float(os.environ.get("M2_EPS", "0.005")), int(os.environ.get("M2_N", "1500"))


def consistent(cfg):
    """value lists are DERIVED (fix 2026-12-05): v[l][h] = tails of every used path that starts at head (l,h), recursively;
    heads no used path goes through lose their q / k lists. Folding a v entry alone was meaningless (the surrogate computes
    a path through a head from the path itself), so v entries are never fold candidates."""
    from ibdecomp.path_relevance import PAT
    L = [k for k in cfg if k != "lm_head"]
    dead = {f"mlp-{l}" for l in L if not cfg[l]["mlp"]}     # an MLP with no inputs is a constant: fold its routes too
    if dead:
        from ibdecomp.path_relevance import PAT as _P
        keep = lambda p_: not (_P.findall(p_)[-1] in dead)
        cfg["lm_head"] = [p_ for p_ in cfg["lm_head"] if keep(p_)]
        for l in L:
            cfg[l]["mlp"] = [p_ for p_ in cfg[l]["mlp"] if keep(p_)]
            for s_ in "qk":
                for h in cfg[l][s_]:
                    cfg[l][s_][h] = [p_ for p_ in cfg[l][s_][h] if keep(p_)]
    for l in L:
        for h in cfg[l]["v"]:
            cfg[l]["v"][h] = []
    todo = list(cfg["lm_head"]) + [p for l in L for p in cfg[l]["mlp"]] + [p for l in L for s in "qk" for ps in cfg[l][s].values() for p in ps]
    used = set()
    while todo:
        p = todo.pop(); nodes = PAT.findall(p)
        if len(nodes) < 2:
            continue
        _, l, h = nodes[0].split("-"); l, h = int(l), int(h); tail = "-".join(nodes[1:])
        used.add((l, h))
        if tail not in cfg[l]["v"][h]:
            cfg[l]["v"][h].append(tail); todo.append(tail)
    for l in L:
        for s in "qk":
            for h in cfg[l][s]:
                if (l, h) not in used:
                    cfg[l][s][h] = []
    return cfg


def paths_of(cfg):
    out = [(("lm_head",), p) for p in cfg["lm_head"]]
    for l in sorted(k for k in cfg if k != "lm_head"):
        out += [(("mlp", l), p) for p in cfg[l]["mlp"]]
        for s in "qkv":
            if s == "v":
                continue
            for h in sorted(cfg[l][s]):
                out += [((s, l, h), p) for p in cfg[l][s][h]]
    return out


def tgt(cfg, con):
    return cfg["lm_head"] if con[0] == "lm_head" else (cfg[con[1]]["mlp"] if con[0] == "mlp" else cfg[con[1]][con[0]][con[2]])


def value_pair(R, v, c, toks):
    """(u(BOS), u(c)) for a value setting on line v: BOS = first token / position 0"""
    _, l_, h_, src = v.split("-"); p = f"blocks.{l_}."
    E = R.sd["embed.W_E"] if src == "wte" else R.sd["pos_embed.W_pos"]
    b = int(toks[0, 0]) if src == "wte" else 0
    u = lambda i: (E[i] @ R.sd[p + "attn.W_V"][int(h_)] @ R.sd[p + "attn.W_O"][int(h_)]).view(1, 1, -1)
    return (u(b), u(c))


def qk_tests(cfg):
    return [(f"delete_{s} L{l}H{h} {p}", (f"delete_{s}", l, h, p)) for l in sorted(k for k in cfg if k != "lm_head")
            for s in "qk" for h in sorted(cfg[l][s]) for p in cfg[l][s][h]]


def program_answers(R, cfg, toks, tests, perm):
    Rr = Restricted(R, cfg, global_means=True)
    base, _ = Rr.forward(toks); _, dc = Rr.forward(toks[perm])
    present = {p for _, p in paths_of(cfg)} | {f"mlp-{l}" for l in cfg if l != "lm_head" and cfg[l]["mlp"]}
    out = {}
    for name, iv in tests:
        if iv is None:
            out[name] = base; continue
        k = iv[0]
        if k == "swap_head":
            out[name] = Rr.forward(toks, iv=iv, donor_cache=dc)[0]
        elif k == "delete_output":
            out[name] = Rr.forward(toks, iv=iv)[0]
        elif k == "delete_line":
            out[name] = Rr.forward(toks, iv=iv, line_mean=Rr.line_mean(iv[1]))[0] if iv[1] in present else base
        elif k in ("delete_q", "delete_k"):        # the stand-in replaces a path left out of a consumer by its global mean
            _, l_, h_, p_ = iv
            if p_ in cfg[l_][k[-1]][h_]:
                c2 = copy.deepcopy(cfg); c2[l_][k[-1]][h_].remove(p_)
                out[name] = Restricted(R, c2, global_means=True).forward(toks)[0]
            else:
                out[name] = base
        else:
            out[name] = Rr.forward(toks, iv=("value", iv[1]), value_vec=value_pair(R, iv[1], iv[2], toks))[0]
    return out


def network_answers_all(R, toks, tests, perm):
    _, dnet = rv.network_answers(R, toks[perm], ("none",))
    base, _ = rv.network_answers(R, toks, ("none",))
    out = {}
    for name, iv in tests:
        if iv is None:
            out[name] = base
        elif iv[0] == "swap_head":
            out[name] = rv.network_answers(R, toks, iv, dnet)[0]
        elif iv[0] == "delete_output":
            out[name] = rv.network_answers(R, toks, iv)[0]
        elif iv[0] == "delete_line":
            out[name] = rv.network_answers(R, toks, ("delete_line", iv[1], rv.net_line_mean(R, iv[1])))[0]
        elif iv[0] in ("delete_q", "delete_k"):
            _, cc = rv.network_answers(R, R.toks, ("none",))
            m_ = rv.comp_net(R, iv[3], cc).mean((0, 1), keepdim=True)          # global mean (inputs x positions)
            out[name] = rv.network_answers(R, toks, iv + (m_,))[0]
        else:
            out[name] = rv.network_answers(R, toks, ("value", iv[1], value_pair(R, iv[1], iv[2], toks)))[0]
    return out


for name in sys.argv[1:]:
    t0 = time.perf_counter()
    st = json.load(open(ROOT / "runs/V1" / name / "structure.json"))
    cfg = rv.int_cfg(st["config"])
    c, sd, cfgm, toks = rv.i5.setup(name)
    toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(21))[:N_IN]]
    R = PathRelevance(sd, cfgm, toks, const_test=False)
    tests = rv.build_tests(R, cfg, toks)                     # FIXED: from the unfolded structure
    if os.environ.get("M2_QK", "1") == "1":
        tests += qk_tests(cfg)                               # q / k constant replacements (2026-12-05)
    perm = torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(9))
    net = network_answers_all(R, toks, tests, perm)
    score = lambda cf: {n: (a == net[n]).float().mean().item() for n, a in program_answers(R, cf, toks, tests, perm).items()}
    cur = score(cfg); start = dict(cur)
    idx = torch.arange(R.N)
    var = []
    for con, p in paths_of(cfg):
        v = R.comp(p, idx)
        var.append((((v - v.mean((0, 1), keepdim=True)).norm(dim=-1).mean() / (v.norm(dim=-1).mean() + 1e-9)).item(), con, p))
    var.sort(key=lambda x: x[0])
    folded, log = [], []
    for rel, con, p in var:
        trial = copy.deepcopy(cfg)
        if p not in tgt(trial, con):
            continue                                         # already gone (its head left the program)
        tgt(trial, con).remove(p); consistent(trial)
        new = score(trial)
        ok = all(new[t] >= min(TOL, cur[t]) - EPS for t in cur)
        worst = min(cur, key=lambda t: new[t] - cur[t])
        log.append(dict(consumer=str(con), path=p, variability=round(rel, 4), accepted=ok, worst_test=worst,
                        worst_change=round(new[worst] - cur[worst], 4)))
        if ok:
            cfg, cur = trial, new; folded.append((str(con), p))
        print(f"{name} {'FOLD' if ok else 'keep'} {str(con):18s} {p:45s} var {rel:.3f}  worst {worst} {new[worst] - cur[worst]:+.3f}"
              if not ok else f"{name} FOLD {str(con):18s} {p:45s} var {rel:.3f}", flush=True)
    out = ROOT / os.environ.get("M2_OUT", "runs/M2") / name; out.mkdir(parents=True, exist_ok=True)
    size0, size1 = st["size"], construct.config_size(cfg)
    passing = lambda d: sum(v >= TOL for v in d.values())
    summ = dict(model=name, size_before=size0, size_after=size1, n_folded=len(folded), n_tests=len(tests),
                passing_before=passing(start), passing_after=passing(cur), clean_before=round(start["clean"], 4),
                clean_after=round(cur["clean"], 4), seconds=round(time.perf_counter() - t0, 1))
    json.dump(dict(summ, folded=folded, log=log, tests_before=start, tests_after=cur), open(out / "fold.json", "w"), indent=1)
    json.dump(dict(st, size=size1, config={str(k): v for k, v in cfg.items()}, m2_folded=folded), open(out / "structure.json", "w"), indent=1)
    print("SUMMARY", json.dumps(summ), flush=True)
