"""Decompiler v1, step S3: counterexample-guided repair of a program structure (stage-2 config).
1. Suite on the RESTRICTED network (src/ibdecomp/restricted.py, the structure with exact weights) vs the real network:
   clean; swap each program head; delete each output path; delete each line; value interventions (aggregates over
   wte / wpe, every category, all positions).
2. While some test is below TOL and the budget allows: for every candidate path (an excluded leaf path into a consumer
   of the program: q / k / v of program heads, program MLPs, unembedding), score the suite with the path added; add the
   candidate that raises the worst failing test most (ties: mean). Stop when no candidate improves.
3. Write the repaired config; refit with the decompiler (as decompile_v1) separately.
usage: python scripts/repair_v1.py <model> [--budget 6]"""
import argparse, importlib.util, json, sys, time, copy
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("i5", ROOT / "scripts" / "i5_head_consistency.py")
i5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(i5)
from ibdecomp.path_relevance import PathRelevance, PAT  # noqa: E402
from ibdecomp.restricted import Restricted  # noqa: E402
from ibdecomp import construct  # noqa: E402
torch.set_grad_enabled(False); torch.set_num_threads(4)
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--budget", type=int, default=6)
ap.add_argument("--n_in", type=int, default=1500)
a = ap.parse_args(); TOL = 0.9


def int_cfg(js):
    out = {}
    for k, v in js.items():
        if k == "lm_head":
            out[k] = list(v)
        else:
            out[int(k)] = {kk: ({int(h): list(p) for h, p in vv.items()} if isinstance(vv, dict) else list(vv)) for kk, vv in v.items()}
    return out


def network_answers(R, toks, iv, dcache_net=None):
    """real network under the same intervention (TL forward via R's machinery)"""
    M, sd = R.M, R.sd
    x = M.embed(toks); T = toks.shape[1]
    caches = dict(toks=toks, A={}, ho={}, mlp={})
    for l in range(R.L):
        A_l, hs = [], []
        for h in range(R.H):
            xq = xk = x
            if iv[0] in ("delete_q", "delete_k") and iv[1] == l and iv[2] == h:   # path iv[3] in q / k := constant iv[4]
                d_ = iv[4] - comp_net(R, iv[3], caches)
                if iv[0] == "delete_q":
                    xq = x + d_
                else:
                    xk = x + d_
            A, o = R._head(l, h, xq, xk, x); A_l.append(A); hs.append(o)
        ho = torch.stack(hs, 2); caches["A"][l] = torch.stack(A_l, 1); caches["ho"][l] = ho.clone()
        if iv[0] == "swap_head" and iv[1] == l:
            ho[:, :, iv[2]] = dcache_net["ho"][l][:, :, iv[2]]
        if iv[0] in ("delete_line", "value") and iv[1].startswith("attn_output"):
            nodes = PAT.findall(iv[1]); _, vl, vh = nodes[0].split("-")
            if int(vl) == l:
                cur = comp_net(R, iv[1], caches)
                if iv[0] == "delete_line":
                    new = iv[2]
                elif isinstance(iv[2], tuple):          # (u(BOS), u(c)): keep the head's attention on position 0
                    w = caches["A"][l][:, int(vh), :, 0:1]; new = w * iv[2][0] + (1 - w) * iv[2][1]
                else:
                    new = iv[2].expand_as(cur)
                ho[:, :, int(vh)] += new - cur
        xm = x + ho.sum(2) + sd[f"blocks.{l}.attn.b_O"]
        m = R._mlp(l, xm)
        if iv[0] == "delete_line" and iv[1] == f"mlp-{l}":
            m = iv[2].expand_as(m)
        caches["mlp"][l] = m
        x = xm + m
    if iv[0] == "delete_output":
        x = x - comp_net(R, iv[1], caches)
    return M.logits(x)[:, 1:].argmax(-1), caches


def comp_net(R, path, caches):
    nodes = PAT.findall(path); last = nodes[-1]; T = caches["toks"].shape[1]
    if last == "wte":
        v = R.sd["embed.W_E"][caches["toks"]]
    elif last == "wpe":
        v = R.sd["pos_embed.W_pos"][:T].expand(caches["toks"].shape[0], -1, -1)
    else:
        v = caches["mlp"][int(last[4:])]
    for nd in reversed(nodes[:-1]):
        _, l_, h_ = nd.split("-"); l_, h_ = int(l_), int(h_)
        p = f"blocks.{l_}."
        v = caches["A"][l_][:, h_] @ (v @ R.sd[p + "attn.W_V"][h_]) @ R.sd[p + "attn.W_O"][h_]
    return v


def build_tests(R, cfg, toks):
    """list of (name, network-side iv, restricted-side spec)"""
    tests = [("clean", None)]
    heads = sorted({(l, h) for l in range(R.L) for h in range(R.H) if any(cfg[l][s][h] for s in "qkv")})
    for l, h in heads:
        tests.append((f"swap L{l}H{h}", ("swap_head", l, h)))
    for p in cfg["lm_head"]:
        tests.append((f"delete output {p}", ("delete_output", p)))
    lines = sorted({f"attn_output-{l}-{h}-{s}" for l in range(R.L) for h in range(R.H) for s in cfg[l]["v"][h]} |
                   {f"mlp-{l}" for l in range(R.L) if cfg[l]["mlp"]})
    for v in lines:
        tests.append((f"delete line {v}", ("delete_line", v)))
    for v in lines:
        src = v.split("-")[-1]
        if v.startswith("attn_output") and v.count("attn_output") == 1 and src in ("wte", "wpe"):
            # real values only (2026-12-05): input tokens (not BOS / PAD), positions after BOS
            cats = sorted(set(toks[:, 1:].flatten().tolist())) if src == "wte" else range(1, toks.shape[1])
            for c in cats:
                tests.append((f"value {v}={c}", ("value", v, c)))
    return tests


def run_suite(R, cfg, toks, tests, net_cache):
    Rr = Restricted(R, cfg)
    g = torch.Generator().manual_seed(9); perm = torch.randperm(toks.shape[0], generator=g)
    base_r, _ = Rr.forward(toks); _, dcache_r = Rr.forward(toks[perm])
    out = {}
    for name, iv in tests:
        if iv is None:
            out[name] = (base_r == net_cache["base"]).float().mean().item(); continue
        kind = iv[0]
        if kind == "swap_head":
            pr, _ = Rr.forward(toks, iv=("swap_head", iv[1], iv[2]), donor_cache=dcache_r)
            nn, _ = network_answers(R, toks, ("swap_head", iv[1], iv[2]), net_cache["donor"])
        elif kind == "delete_output":
            pr, _ = Rr.forward(toks, iv=iv); nn, _ = network_answers(R, toks, iv)
        elif kind == "delete_line":
            lm = Rr.line_mean(iv[1])
            pr, _ = Rr.forward(toks, iv=iv, line_mean=lm)
            meanc = net_cache["line_mean"].setdefault(iv[1], net_line_mean(R, iv[1]))
            nn, _ = network_answers(R, toks, ("delete_line", iv[1], meanc))
        else:  # value
            v, c = iv[1], iv[2]
            _, l_, h_, src = v.split("-")
            p = f"blocks.{l_}."
            emb = R.sd["embed.W_E"][c] if src == "wte" else R.sd["pos_embed.W_pos"][c]
            vec = (emb @ R.sd[p + "attn.W_V"][int(h_)] @ R.sd[p + "attn.W_O"][int(h_)]).view(1, 1, -1)
            pr, _ = Rr.forward(toks, iv=("value", v), value_vec=vec)
            nn, _ = network_answers(R, toks, ("value", v, vec))
        out[name] = (pr == nn).float().mean().item()
    return out


def net_line_mean(R, var):
    _, caches = network_answers(R, R.toks, ("none",))
    if var.startswith("mlp"):
        return caches["mlp"][int(var[4:])].mean(0, keepdim=True)
    return comp_net(R, var, caches).mean(0, keepdim=True)


def candidates(R, cfg):
    cands = []
    cons = [("lm_head",)] + [("mlp", l) for l in range(R.L) if cfg[l]["mlp"]] + \
           [("head", l, h, s) for l in range(R.L) for h in range(R.H) for s in "qkv" if any(cfg[l][x][h] for x in "qkv")]
    for con in cons:
        cur = cfg["lm_head"] if con[0] == "lm_head" else (cfg[con[1]]["mlp"] if con[0] == "mlp" else cfg[con[1]][con[3]][con[2]])
        for s_ in R.first_order_sources(con):
            for leaf in construct._expand(R, s_):
                if leaf not in cur and leaf.count("attn_output") <= 2:
                    cands.append((con, leaf))
    return cands


def head_bundles(R, cfg):
    """candidate type 2: a head not in the program, added with ALL its q / k / v input leaf paths and its output paths
    into the unembedding (a dormant head needs its attention inputs to wake up; single paths cannot do it)"""
    out = []
    for l in range(R.L):
        for h in range(R.H):
            if any(cfg[l][x][h] for x in "qkv"):
                continue
            srcs = [leaf for s_ in R.first_order_sources(("head", l, h, "q")) for leaf in construct._expand(R, s_)
                    if leaf.count("attn_output") <= 1]
            out.append((("bundle", l, h), srcs))
    return out


def add_bundle(cfg, l, h, srcs):
    c2 = copy.deepcopy(cfg)
    for side in "qkv":
        c2[l][side][h] = sorted(set(c2[l][side][h]) | set(srcs))
    c2["lm_head"] = sorted(set(c2["lm_head"]) | {f"attn_output-{l}-{h}-{s}" for s in srcs})
    return c2


def add(cfg, con, leaf):
    if con[0] == "bundle":
        return add_bundle(cfg, con[1], con[2], leaf)
    c2 = copy.deepcopy(cfg)
    if con[0] == "lm_head":
        c2["lm_head"].append(leaf)
    elif con[0] == "mlp":
        c2[con[1]]["mlp"].append(leaf)
    else:
        c2[con[1]][con[3]][con[2]].append(leaf)
    return c2


def main():
    t0 = time.perf_counter()
    name = a.model
    out = ROOT / "runs" / "V1" / name
    c, sd, cfgm, toks = i5.setup(name)
    toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(0))[:a.n_in]]
    R = PathRelevance(sd, cfgm, toks)
    cfg = int_cfg(json.load(open(out / "structure.json"))["config"])
    construct._close(R, {}, cfg)
    g = torch.Generator().manual_seed(9); perm = torch.randperm(toks.shape[0], generator=g)
    nb, _ = network_answers(R, toks, ("none",)); _, nd = network_answers(R, toks[perm], ("none",))
    net_cache = dict(base=nb, donor=nd, line_mean={})
    tests = build_tests(R, cfg, toks)
    cur = run_suite(R, cfg, toks, tests, net_cache)
    worst = lambda s: min(s.values())
    log = [dict(step="initial", size=construct.config_size(cfg), worst=round(worst(cur), 4),
                failing={k: round(v, 4) for k, v in cur.items() if v < TOL})]
    print("initial:", log[-1], flush=True)
    for it in range(a.budget):
        failing = [k for k, v in cur.items() if v < TOL]
        if not failing:
            break
        best = None
        for con, leaf in candidates(R, cfg) + head_bundles(R, cfg):
            c2 = add(cfg, con, leaf); construct._close(R, {}, c2)
            tests2 = build_tests(R, c2, toks)
            s2 = run_suite(R, c2, toks, tests2, net_cache)
            score = (min(s2.get(k, 1.0) for k in failing), sum(s2.values()) / len(s2))
            if best is None or score > best[0]:
                best = (score, con, leaf, c2, s2, tests2)
        if best is None or best[0][0] <= min(cur[k] for k in failing) + 1e-4:
            log.append(dict(step="stop: no candidate improves the worst failing test")); print(log[-1], flush=True); break
        (_, con, leaf, cfg, cur, tests) = best
        log.append(dict(step=f"add {leaf} -> {con}", size=construct.config_size(cfg), worst=round(worst(cur), 4),
                        failing={k: round(v, 4) for k, v in cur.items() if v < TOL}))
        print(log[-1], flush=True)
    res = dict(model=name, final_size=construct.config_size(cfg), final_suite={k: round(v, 4) for k, v in cur.items()},
               log=log, seconds=round(time.perf_counter() - t0, 1), config={str(k): v for k, v in cfg.items()})
    json.dump(res, open(out / "repair.json", "w"), indent=1, default=str)
    print("final size", res["final_size"], "worst", round(worst(cur), 4), "seconds", res["seconds"], flush=True)


if __name__ == "__main__":
    main()
