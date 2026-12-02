"""Path-aware decompiler v1, construction (notes/decompiler_v1_design.md, steps S1-S2 and the injection into the
decompiler's stage 3). No-LayerNorm (InterpBench) models first; LayerNorm models need LN variances (see make_stage3_input).

S1 relevance: PathRelevance (anchored, δ) + backup groups (joint swaps of individually irrelevant nodes, greedy minimal).
S2 structure: relevant paths per consumer -> the decompiler's stage-2 (full-path) config
     {layer: {"q": {h: [p]}, "k": {h: [p]}, "v": {h: [p]}, "mlp": [p]}, "lm_head": [p]}
   * a relevant path ending in a whole head with no relevant child ("distributed") is expanded into all its children;
   * closure: every path through head g needs its tail in g's value list; every path ending in mlp-l needs MLP l's inputs.
Injection: a fake stage-2 run dir (output.json + OptimalAblationVectors for the config) consumed by stage 3 with sparsity
coefficient 0, i.e. the decompiler only fits its constants (output OA vectors, query biases) for OUR structure.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from .path_relevance import PAT, PathRelevance, cname, relevant_leaf_paths

LEAF = re.compile(r"^(wte|wpe|mlp-\d+)$")


# ----------------------------------------------------------------------------- S1
def backup_members(R: PathRelevance, max_candidates=14):
    """Individually irrelevant nodes whose JOINT whole-output swap is relevant -> greedy minimal subset(s)."""
    nodes = R.node_relevance()
    irrelevant = sorted(k for k, v in nodes.items() if not v[0])
    if not irrelevant or not R.check_nodes(irrelevant)[0]:
        return nodes, [], []
    groups, pool = [], list(irrelevant)
    while pool and R.check_nodes(pool)[0] and len(groups) < 4:
        S = list(pool)
        for n in sorted(pool):  # greedy elimination -> one minimal group
            T = [x for x in S if x != n]
            if T and R.check_nodes(T)[0]:
                S = T
        groups.append(S)
        pool = [x for x in pool if x not in S]
    members = sorted({m for g in groups for m in g})
    return nodes, groups, members


def _node_key(n):
    if n.startswith("attn_output"):
        _, l, h = n.split("-"); return ("head", int(l), int(h))
    return ("mlp", int(n[4:]))


def relevance(sd, cfg, toks, delta=0.01, n_donors=5, context=True, ctx_n=1500, ctx_donors=3):
    """S1. context=True (V1b fix 2026-12-01): a backup member's paths are individually irrelevant by definition (its
    partners cover for it), so S2 never kept them. For each member n of each backup group, rerun the anchored path
    search with the OTHER members held at their clean mean (inputs x positions); n's paths that are relevant in that
    context join the result. Paths through, or consumers of, the ablated members are discarded."""
    R = PathRelevance(sd, cfg, toks, delta=delta, n_donors=n_donors)
    nodes, groups, members = backup_members(R)
    res = R.run(anchored=True, extra_anchor_nodes=members)
    rel_nodes = sorted({k for k, v in nodes.items() if v[0]})
    ctx_log = []
    if context and groups:
        gm = {}
        for n in members:
            k = _node_key(n)
            gm[n] = R.ho[k[1]][:, :, k[2]].mean((0, 1)) if k[0] == "head" else R.mlp[k[1]].mean((0, 1))
        sub = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(11))[:ctx_n]]
        for G in groups:
            for n in G:
                others = [m for m in G if m != n]
                Rn = PathRelevance(sd, cfg, sub, delta=delta, n_donors=ctx_donors, ablate={_node_key(m): gm[m] for m in others})
                rn = Rn.run(anchored=True, anchors=set(rel_nodes) | {n})
                added = 0
                for ckey, d in rn.items():
                    cnode = ckey if ckey.startswith("mlp") else (None if ckey == "lm_head" else
                            "attn_output-" + ckey.split(".")[0][1:].replace("H", "-"))
                    if cnode in others:
                        continue
                    for path, e in d.items():
                        if not e["relevant"] or any(x in others for x in PAT.findall(path)):
                            continue
                        if not res.get(ckey, {}).get(path, {}).get("relevant"):
                            res.setdefault(ckey, {})[path] = dict(e, context=n); added += 1
                ctx_log.append(dict(member=n, ablated=others, paths_added=added))
    return R, res, dict(node_relevance={k: v[0] for k, v in nodes.items()}, backup_groups=groups, anchors_added=members,
                        context_runs=ctx_log)


# ----------------------------------------------------------------------------- S2
def _expand(R: PathRelevance, path):
    """expand a path ending in a whole head into all leaf-terminated paths (wte / wpe / mlp-l)"""
    last = PAT.findall(path)[-1]
    if not last.startswith("attn_output"):
        return [path]
    out = []
    for ch in R.children(path):
        out += _expand(R, ch)
    return out


def consumer_leaf_paths(R: PathRelevance, res, consumer_name):
    """relevant, leaf-terminated paths into a consumer (distributed whole-head leaves expanded)"""
    leaves = relevant_leaf_paths({consumer_name: res.get(consumer_name, {})}).get(consumer_name, [])
    out = []
    for l_ in leaves:
        out += _expand(R, l_["path"]) if l_["distributed"] else [l_["path"]]
    return sorted(set(out))


def _full_input(R, con, idx):
    if con[0] == "lm_head":
        return R.final[idx]
    if con[0] == "mlp":
        return R.mid[con[1]][idx]
    return R.pre[con[1]][idx]


def _consumers(R, cfg):
    cs = [(("lm_head",), cfg["lm_head"])]
    for l in range(R.L):
        if cfg[l]["mlp"]:
            cs.append((("mlp", l), cfg[l]["mlp"]))
        for h in range(R.H):
            for side in "qkv":
                if cfg[l][side][h]:
                    cs.append((("head", l, h, side), cfg[l][side][h]))
    return cs


@torch.no_grad()
def rest_effect(R, con, paths, extra=()):
    """fraction of (sampled) inputs whose answer changes when EVERYTHING the consumer reads outside `paths` (+extra)
    is replaced by its mean over inputs and positions - exactly what the program's stand-in does."""
    keep = list(paths) + list(extra)
    idx_all = R.const_idx
    def rest(idx):
        full = _full_input(R, con, idx)
        return full - sum((R.comp(p, idx) for p in keep), torch.zeros_like(full))
    g = rest(idx_all).mean((0, 1), keepdim=True)
    return R._const_frac(lambda idx: R._run(con, g - rest(idx), idx))


def complete(R, cfg, max_add=6, log=None):
    """Consumer completeness (V1b fix, 2026-12-01; 19n): per program consumer, if the joint constant-replacement of
    everything outside its config paths is relevant (> delta), greedily add the first-order source that most reduces
    that effect, until irrelevant or max_add. Catches inputs that are redundant WITHIN a consumer (each irrelevant alone,
    the set relevant), which per-path checks cannot see. Whole-head sources are expanded into leaf paths."""
    changed = False
    for con, paths in _consumers(R, cfg):
        eff = rest_effect(R, con, paths)
        added = []
        while eff > R.delta and len(added) < max_add:
            cands = [s_ for s_ in R.first_order_sources(con) if s_ not in paths and s_ not in added]
            if not cands:
                break
            scored = sorted((rest_effect(R, con, paths, added + [s_]), s_) for s_ in cands)
            if scored[0][0] >= eff - 1e-9:
                break
            eff, best = scored[0]; added.append(best)
        if added:
            leaves = sorted({lf for s_ in added for lf in _expand(R, s_)})
            tgt = cfg["lm_head"] if con[0] == "lm_head" else (cfg[con[1]]["mlp"] if con[0] == "mlp" else cfg[con[1]][con[3]][con[2]])
            new = [lf for lf in leaves if lf not in tgt]
            tgt.extend(new); changed = changed or bool(new)
            if log is not None:
                log.append(dict(consumer=str(con), added_sources=added, leaf_paths=len(new), rest_effect_after=round(eff, 4)))
    return changed


def _cfg_target(cfg, con):
    return cfg["lm_head"] if con[0] == "lm_head" else (cfg[con[1]]["mlp"] if con[0] == "mlp" else cfg[con[1]][con[3]][con[2]])


@torch.no_grad()
def repair_precheck(R, res, cfg, gate=0.9, n=1500, max_rounds=12, top_consumers=3, log=None):
    """Program-level completeness (V1b fix 2, 2026-12-01; 19n). `complete` tests each consumer on the EXACT network, where
    every leftover input is harmless (<= delta); inside the program the stand-in errors compound (19n: 0.77; every q/k
    input exact jointly 0.92). Greedy on the pre-check itself (Restricted, global stand-ins):
      1. oracle per consumer: give it its exact full input -> agreement gain; keep the top consumers;
      2. oracle per (consumer, first-order source): stand-in = mean(rest - src) + exact src -> gain;
      3. add the best source's leaf paths, close, rebuild; repeat until agreement >= gate (or no gain / max_rounds).
    Returns the final agreement on the sample."""
    from .restricted import Restricted
    idx = torch.randperm(R.N, generator=torch.Generator().manual_seed(17))[:min(n, R.N)]
    tk, ref = R.toks[idx], R.base[idx]
    agree = lambda Rr: (Rr.forward(tk)[0] == ref).float().mean().item()
    Rr = Restricted(R, cfg, global_means=True); cur = agree(Rr)
    for rnd in range(max_rounds):
        if cur >= gate:
            break
        cons = Rr.consumers(); saved = dict(Rr.means); cscore = []
        for con, paths in cons:
            full = Rr._full_input(con, idx)
            Rr.means[con] = full - sum((R.comp(p, idx) for p in paths), torch.zeros_like(full))
            cscore.append((agree(Rr), con, paths)); Rr.means = dict(saved)
        cscore.sort(key=lambda x: -x[0])
        best = (cur, None, None)
        for _, con, paths in cscore[:top_consumers]:
            covered = set(paths)
            for s_ in R.first_order_sources(con):
                if s_ in covered or all(lf in covered for lf in _expand(R, s_)):
                    continue
                sv = R.comp(s_, idx)
                Rr.means[con] = saved[con] - sv.mean((0, 1), keepdim=True) + sv
                g = agree(Rr); Rr.means = dict(saved)
                if g > best[0]:
                    best = (g, con, s_)
        if best[1] is None:
            if log is not None:
                log.append(dict(round=rnd, agreement=round(cur, 4), stop="no source improves the pre-check",
                                consumer_oracle=[(str(c_), round(a_, 4)) for a_, c_, _ in cscore[:top_consumers]]))
            break
        tgt = _cfg_target(cfg, best[1])
        new = [lf for lf in _expand(R, best[2]) if lf not in tgt]; tgt.extend(new)
        _close(R, res, cfg)
        Rr = Restricted(R, cfg, global_means=True); prev, cur = cur, agree(Rr)
        if log is not None:
            log.append(dict(round=rnd, consumer=str(best[1]), source=best[2], leaf_paths=len(new), oracle=round(best[0], 4),
                            agreement_before=round(prev, 4), agreement_after=round(cur, 4), size=config_size(cfg)))
        print("repair:", log[-1] if log else (best, cur), flush=True)
    return cur


def build_stage2_config(R: PathRelevance, res):
    L, H = R.L, R.H
    cfg = {l: {"q": {h: [] for h in range(H)}, "k": {h: [] for h in range(H)}, "v": {h: [] for h in range(H)}, "mlp": []}
           for l in range(L)}
    cfg["lm_head"] = []
    for c in res:
        paths = consumer_leaf_paths(R, res, c)
        if c == "lm_head":
            cfg["lm_head"] = paths
        elif c.startswith("mlp"):
            cfg[int(c[4:])]["mlp"] = paths
        else:
            hd, side = c.split(".")
            l, h = map(int, hd[1:].split("H"))
            cfg[l][side][h] = paths
    _close(R, res, cfg)
    cfg["_completion_log"] = []
    for _ in range(4):                       # completeness may add heads / MLPs, which need closing again
        if not complete(R, cfg, log=cfg["_completion_log"]):
            break
        _close(R, res, cfg)
    return cfg


def _close(R, res, cfg, qk_done=None):
    """closure: tails of head paths in the head's value list; MLP inputs for every MLP used as a source;
    q / k inputs for every head in the program (fix 2026-12-01, V1b): a head added only through its value paths had
    EMPTY q / k (uniform or token-only attention). Each program head now gets (a) its relevant q / k sources (single-swap
    checked, as MLP inputs) and (b) always the position embedding `wpe`: position-only paths cannot be tested by swaps
    (all inputs share positions) - untestable is not irrelevant (E014)."""
    qk_done = set() if qk_done is None else qk_done
    changed = True
    while changed:
        changed = False
        for l in range(R.L):
            for h in range(R.H):
                if not any(cfg[l][s][h] for s in "qkv") or (l, h) in qk_done:
                    continue
                qk_done.add((l, h))
                for side in "qk":
                    cur = set(cfg[l][side][h])
                    if not cur - {"wpe"}:
                        con = ("head", l, h, side)
                        for s_ in R.first_order_sources(con):
                            if R.check(con, s_)[0]:
                                cur |= set(_expand(R, s_))
                    cur.add("wpe")
                    if cur != set(cfg[l][side][h]):
                        cfg[l][side][h] = sorted(cur); changed = True
        used = list(cfg["lm_head"])
        for l in range(R.L):
            used += cfg[l]["mlp"]
            for side in "qkv":
                for h in range(R.H):
                    used += cfg[l][side][h]
        for p in used:
            nodes = PAT.findall(p)
            for i, nd in enumerate(nodes[:-1]):                     # head nodes along the path
                _, l_, h_ = nd.split("-")
                tail = "-".join(nodes[i + 1:])
                if tail not in cfg[int(l_)]["v"][int(h_)]:
                    cfg[int(l_)]["v"][int(h_)].append(tail); changed = True
            if nodes[-1].startswith("mlp"):
                ml = int(nodes[-1][4:])
                if not cfg[ml]["mlp"]:
                    # MLP used as a source but not anchored: take its relevant inputs (computed on demand)
                    con = ("mlp", ml)
                    paths = []
                    for s_ in R.first_order_sources(con):
                        if R.check(con, s_)[0]:
                            paths += _expand(R, s_)
                    cfg[ml]["mlp"] = sorted(set(paths)) or [s for s in R.first_order_sources(con) if LEAF.match(s)]
                    changed = True


def config_size(cfg):
    n = len(cfg["lm_head"])
    for l, v in cfg.items():
        if l == "lm_head":
            continue
        n += len(v["mlp"]) + sum(len(x) for side in "qkv" for x in v[side].values())
    return n


# ----------------------------------------------------------------------------- injection into stage 3
@torch.no_grad()
def standin_init(model, cfg, ids, pos):
    """Analytic stand-ins in the converted (HF) model's own residual space (V1b fix, 2026-12-01).
    The decompiler's stages 1-2 normally TRAIN the stand-ins before stage 3; our injection skips them, so starting from
    zero leaves e.g. query biases far off (model 14: L1H2's attention wrong, stage 3 stuck). Here, from one forward pass
    of the full converted model (linearised LayerNorm = zero-mean projection, as in the decompiler's hooks):
      MLP l stand-in   = mean over inputs and positions of (MLP l's input  - its config paths)
      output stand-in  = mean of (final residual - lm_head config paths)
      query bias (l,h) = zm(mean of (layer-l input - head's q config paths)) @ W_Q[h]
    Returns ({("lm_head",) or (l, "mlp"): vec}, {(l, h): q-bias vec})."""
    tr = model.transformer
    L, H = len(tr.h), tr.h[0].attn.num_heads
    D = model.config.n_embd; dh = tr.h[0].attn.head_dim; sp = tr.h[0].attn.split_size
    cap = {"pre": {}, "mid": {}, "mlp": {}}
    hooks = []
    for l, blk in enumerate(tr.h):
        hooks.append(blk.register_forward_pre_hook(lambda m, i, l=l: cap["pre"].__setitem__(l, i[0])))
        hooks.append(blk.ln_2.register_forward_pre_hook(lambda m, i, l=l: cap["mid"].__setitem__(l, i[0])))
        hooks.append(blk.mlp.register_forward_hook(lambda m, i, o, l=l: cap["mlp"].__setitem__(l, o)))
    hooks.append(tr.ln_f.register_forward_pre_hook(lambda m, i: cap.__setitem__("final", i[0])))
    out = model(input_ids=ids, position_ids=pos, output_attentions=True)
    for h_ in hooks:
        h_.remove()
    A = out.attentions
    zm = lambda x: x - x.mean(-1, keepdim=True)

    def comp(path):
        nodes = PAT.findall(path); last = nodes[-1]
        v = tr.wte(ids) if last == "wte" else (tr.wpe(pos) if last == "wpe" else cap["mlp"][int(last[4:])])
        for nd in reversed(nodes[:-1]):
            _, l_, h_ = nd.split("-"); l_, h_ = int(l_), int(h_)
            at = tr.h[l_].attn
            Wv = at.c_attn.weight[:, 2 * sp + h_ * dh: 2 * sp + (h_ + 1) * dh]
            Wo = at.c_proj.weight[h_ * dh:(h_ + 1) * dh]
            v = A[l_][:, h_] @ (zm(v) @ Wv) @ Wo
        return v

    mean = lambda x: x.mean((0, 1))
    oa_init = {("lm_head",): mean(cap["final"] - sum((comp(p) for p in cfg["lm_head"]), torch.zeros(1)))}
    q_init = {}
    for l in range(L):
        if cfg[l]["mlp"]:
            oa_init[(l, "mlp")] = mean(cap["mid"][l] - sum((comp(p) for p in cfg[l]["mlp"]), torch.zeros(1)))
        for h in range(H):
            if cfg[l]["k"][h] or cfg[l]["q"][h]:
                rest = mean(cap["pre"][l] - sum((comp(p) for p in cfg[l]["q"][h]), torch.zeros(1)))
                q_init[(l, h)] = zm(rest.view(1, -1)).view(-1) @ tr.h[l].attn.c_attn.weight[:, h * dh:(h + 1) * dh]
    return oa_init, q_init


def make_stage3_input(model, cfg, out_dir: Path, ln_var_log=None, init_data=None):
    """Write a fake stage-2 run (output.json + oa_vecs.pt) for `cfg`. ln_var_log: None (no-LN models: log var 0) or a
    function vertex -> log variance."""
    from pruning_model import MaskSamplerFullPaths, OptimalAblationVectors
    out_dir.mkdir(parents=True, exist_ok=True)
    ms = MaskSamplerFullPaths(cfg, False)
    init = torch.zeros(len(ms.all_output_vertex))
    if ln_var_log is not None:
        init = torch.tensor([ln_var_log(v) for v in ms.all_output_vertex], dtype=torch.float)
    oa = OptimalAblationVectors(ms.input_vertex, ms.output_vertex, ms.all_output_vertex, ms.mlp_output_vertex, model.config, init)
    if init_data is not None:                       # analytic stand-ins (see standin_init)
        oa_init, q_init = standin_init(model, cfg, *init_data)
        with torch.no_grad():
            for vtx, vec in oa_init.items():
                if vtx in oa.to_out_oa_idx:
                    oa.output_vertex_oa[oa.to_out_oa_idx[vtx]] = vec
        torch.save({f"{l} {h}": v for (l, h), v in q_init.items()}, out_dir / "q_bias_init.pt")
    torch.save(oa, out_dir / "oa_vecs.pt")
    js = {str(k): ({kk: ({str(h): p for h, p in vv.items()} if isinstance(vv, dict) else vv) for kk, vv in v.items()}
                   if isinstance(v, dict) else v) for k, v in cfg.items()}
    json.dump({"result_patching_config_global_iteration_1": js, "acc_match": 0.0, "acc_task": 0.0, "kl_div": 0.0,
               "task_loss": 0.0}, open(out_dir / "output.json", "w"), indent=1)
    return out_dir


def stage3_yaml(base_yaml: dict, input_dir: Path, out_root: Path, exp_name: str, steps=300):
    y = dict(base_yaml)
    y.update(start_stage=3, end_stage=3, input_exp_path=str(input_dir), output_dir=str(out_root), exp_name=exp_name,
             sparsity_coef2_for_pruning=0.0, training_steps2_for_pruning=steps, split_mlps=False)
    return y
