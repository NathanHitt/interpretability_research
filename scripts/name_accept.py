"""Decompiler v1, step S4: accept primitive names only if the named program still behaves like the network under the
line-level suite (design §3, S4). Runs after the decompiler's own primitive matching (postprocess.py).
Suite (each vs the NETWORK): clean answers; single swaps of every program head; deletion of every output term and of
every intermediate line (average value). A named program must be within MARGIN of the unnamed (numeric) program on every
test, or at the tolerance. Otherwise names are reverted greedily (zero primitives and pass-through MLPs first), keeping a
revert only if it improves the worst gap. Writes the accepted primitive config + converted MLPs and regenerates the code.
usage: IB_DECOMPILER=prims PROGRAM_DIR=<run dir> python scripts/name_accept.py <model>"""
import copy, importlib.util, json, os, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dl", ROOT / "scripts" / "e016_delete.py")
dl = importlib.util.module_from_spec(spec); argv = sys.argv[1:]; sys.argv = sys.argv[:1]; spec.loader.exec_module(dl)
v2, S = dl.v2, dl.S
torch.set_grad_enabled(False)
N_IN, MARGIN, TOL = 2000, 0.02, 0.9


def suite(P, net, toks, nbase):
    """{test: per-position agreement with the network}"""
    out = {}
    pbase = P.run(toks)
    out["clean"] = (pbase == nbase).float().mean().item()
    T = toks.shape[1]
    # single head swaps (program heads), 1 donor order
    g = torch.Generator().manual_seed(5); perm = torch.randperm(toks.shape[0], generator=g)
    heads = sorted({(int(x.split("-")[1]), int(x.split("-")[2])) for x in P.variables() if x.startswith("attn_output")})
    _, ncache = net.forward(toks); _, dcache = net.forward(toks[perm])
    for (l, h) in heads:
        nans = net.forward(toks, ("head", l, h), dcache)[0]
        pans = P.run(toks, (lambda s_, pre=f"attn_output-{l}-{h}-": s_.startswith(pre)), toks[perm])
        out[f"swap L{l}H{h}"] = (pans == nans).float().mean().item()
    # output-term deletions
    for inter in list(P.prims["lm_head"].keys()):
        p_ = inter.activation_name_to_keep
        if p_ == "vocab_bias":
            continue
        old = P.prims["lm_head"][inter]
        P.prims["lm_head"][inter] = dl.AbstractPrimitive(name="predefined_primitive", primitive=dl.ZERO, scaling_factor_primitive=1.0)
        pans = P.run(toks); P.prims["lm_head"][inter] = old
        nans = dl.net_run(net, toks, remove_final=p_)
        out[f"delete output {p_}"] = (pans == nans).float().mean().item()
    # intermediate-line deletions (average value)
    for var in P.variables():
        S.match, S.sym, S.num, S.mode = (lambda s_, vv=var: s_ == vv), {}, {}, "record"
        P.answers(toks); S.mode = None
        if var not in S.sym and var not in S.num:
            continue
        msym = {var: S.sym[var].mean(0, keepdim=True).expand_as(S.sym[var]).clone()} if var in S.sym else {}
        mnum = {var: S.num[var].mean(0, keepdim=True).expand_as(S.num[var]).clone()} if var in S.num else {}
        S.match, S.sym, S.num, S.mode = (lambda s_, vv=var: s_ == vv), msym, mnum, "patch"
        pans = P.answers(toks); S.mode = None
        meanc = net.comp(var, ncache).mean(0, keepdim=True) if var.startswith("attn_output") else ncache["mlp"][int(var.split("-")[1])].mean(0, keepdim=True)
        nans = dl.net_run(net, toks, set_path=(var, meanc))
        out[f"delete line {var}"] = (pans == nans).float().mean().item()
    return {k: round(v, 4) for k, v in out.items()}


def named_items(P):
    items = []
    for inter, prim in P.prims["lm_head"].items():
        if prim is not None and inter.activation_name_to_keep != "vocab_bias":
            items.append(("lm_head", inter))
    for l in [k for k in P.prims if k != "lm_head"]:
        for h in P.prims[l]:
            for inter, prim in P.prims[l][h].items():
                if prim is not None:
                    items.append(((l, h), inter))
    items += [("mlp", k) for k in list(P.conv.keys())]
    # suspicious first: zero primitives and pass-through MLPs
    def susp(it):
        if it[0] == "mlp":
            return 0 if str(P.conv[it[1]][0]).startswith("('keep_one'") or P.conv[it[1]][0] in ("no_op",) or (isinstance(P.conv[it[1]][0], tuple) and P.conv[it[1]][0][0] == "keep_one") else 1
        prim = P.prims["lm_head"][it[1]] if it[0] == "lm_head" else P.prims[it[0][0]][it[0][1]][it[1]]
        nm = getattr(getattr(prim, "primitive", None), "name", "")
        return 0 if nm == "uniform_zeros" else 1
    return sorted(items, key=susp)


def get_item(P, it):
    return P.conv.get(it[1]) if it[0] == "mlp" else (P.prims["lm_head"][it[1]] if it[0] == "lm_head" else P.prims[it[0][0]][it[0][1]][it[1]])


def set_item(P, it, val):
    if it[0] == "mlp":
        if val is None:
            P.conv.pop(it[1], None)
        else:
            P.conv[it[1]] = val
    elif it[0] == "lm_head":
        P.prims["lm_head"][it[1]] = val
    else:
        P.prims[it[0][0]][it[0][1]][it[1]] = val


def gaps(named, base):
    return {k: max(0.0, min(base[k], TOL) - MARGIN - named[k]) for k in base}


def main(name):
    c, sd, cfg, toks = v2.i5.setup(name)
    toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(0))[:N_IN]]
    net = v2.Net(sd, cfg); P = v2.PrimProgram(name)
    nbase, _ = net.forward(toks)
    named_prims, named_conv = copy.copy(P.prims), dict(P.conv)
    # unnamed baseline: every primitive -> None, no MLP conversion
    saved = {it: get_item(P, it) for it in named_items(P)}
    for it in saved:
        set_item(P, it, None)
    base = suite(P, net, toks, nbase)
    for it, val in saved.items():
        set_item(P, it, val)
    cur = suite(P, net, toks, nbase)
    log = [dict(step="all names", suite=cur, worst_gap=max(gaps(cur, base).values()))]
    print("unnamed:", base, "\nnamed:  ", cur, flush=True)
    reverted = []
    for it in named_items(P):
        g0 = max(gaps(cur, base).values())
        if g0 <= 0:
            break
        val = get_item(P, it); set_item(P, it, None)
        new = suite(P, net, toks, nbase); g1 = max(gaps(new, base).values())
        no_worse = all(new[k] >= cur[k] - 0.005 for k in cur)          # no test may get worse (fix, 2026-12-01)
        if g1 < g0 - 1e-4 and no_worse:
            cur = new; reverted.append(str(it)); log.append(dict(step=f"revert {it}", suite=new, worst_gap=g1))
            print("revert", it, "worst gap", round(g0, 4), "->", round(g1, 4), flush=True)
        else:
            set_item(P, it, val)
    exp = ROOT / "runs" / P.src
    res = dict(model=name, program=P.src, unnamed=base, final=cur, reverted=reverted,
               accepted_all=max(gaps(cur, base).values()) <= 0, log=log)
    json.dump(res, open(exp / "name_accept.json", "w"), indent=1, default=str)
    # write the accepted primitive config and converted MLPs, regenerate code
    cf = sorted((exp / "attention_primitives" / "configs").glob("*.json"))[0]
    Pj = json.load(open(cf))
    rv = set(reverted)
    for it in Pj["primitives"]["lm_head"]:
        key = f"('lm_head', LogitsInteraction(activation_name_to_keep='{it['activation_name_to_keep']}'))"
        if key in rv:
            it.clear(); it.update(activation_name_to_keep=key.split("'")[3], primitive=None)
    for l, hv in Pj["primitives"].items():
        if l == "lm_head":
            continue
        for h, d in hv.items():
            for lst in (d["qk_interactions"], d["k_interactions"]):
                for it in lst:
                    key = f"(({int(l)}, {int(h)}), AttentionInteraction(activation_name_to_keep_k='{it['activation_name_to_keep_k']}', activation_name_to_keep_q={repr(it['activation_name_to_keep_q'])}))"
                    if key in rv:
                        for k_ in [k_ for k_ in it if k_ not in ("activation_name_to_keep_q", "activation_name_to_keep_k")]:
                            it.pop(k_)
                        it["primitive"] = None
    json.dump(Pj, open(cf, "w"), indent=2)
    torch.save(P.conv, exp / "converted_mlp.pt")
    for f in ("drasp_code.txt", "drasp_code_noprims.txt", "drasp_matrices.txt"):
        (exp / f).unlink(missing_ok=True)
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, default=str), flush=True)


if __name__ == "__main__":
    for nm in argv:
        main(nm)
