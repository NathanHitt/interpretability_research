"""E016-G: deleting program lines (code-editor mode).
(a) output line (a project term on path p): program -> that term's primitive replaced by zeros; network -> the path's
    direct contribution comp(p) removed from the final residual before the unembedding.
(b) intermediate line (aggregate / MLP variable v): program -> v set to its average value over inputs (per position);
    network -> the aligned path set to its average (per position) at the layer it enters.
Agreement: per position and whole sequence. usage: e016_delete.py <model>[:<program root>] ...  (env IB_DECOMPILER)"""
import importlib.util, json, os, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v2", ROOT / "scripts" / "e013_levelB_v2.py")
v2 = importlib.util.module_from_spec(spec); argv = sys.argv[1:]; sys.argv = sys.argv[:1]; spec.loader.exec_module(v2)
from primitives_classes import AbstractPrimitive  # noqa: E402
from primitives_for_coefficients import LOGITS_ALL_PRIMITIVES, LOGITS_CONST_ALL_PRIMITIVES  # noqa: E402
torch.set_grad_enabled(False)
S = v2.S
N_IN = 3000
ZERO = {p.name: p for p in LOGITS_ALL_PRIMITIVES}["uniform_zeros"]
ZERO_C = {p.name: p for p in LOGITS_CONST_ALL_PRIMITIVES}["uniform_zeros"]


def net_run(net, toks, remove_final=None, set_path=None):
    """remove_final: path whose comp is subtracted from the final residual; set_path: (var, mean_comp) replaces the
    path's contribution inside the head (l,h) of an aggregate var, or MLP l's output for 'mlp-l'."""
    sd = net.sd
    _, cache = net.forward(toks)
    x = net.M.embed(toks)
    for l in range(net.L):
        A, ho = net.attn(l, x)
        if set_path is not None and set_path[0].startswith("attn_output"):
            var, meanc = set_path
            _, vl, vh, *_ = var.split("-")
            if int(vl) == l:
                ho[:, :, int(vh)] += meanc - net.comp(var, cache_now(net, cache, toks))
        xm = x + ho.sum(2) + sd[f"blocks.{l}.attn.b_O"]
        m = net.mlp(l, xm)
        if set_path is not None and set_path[0] == f"mlp-{l}":
            m = set_path[1].expand_as(m)
        x = xm + m
    if remove_final is not None:
        _, c2 = net.forward(toks)
        x = x - net.comp(remove_final, c2)
    return net.M.logits(x)[:, 1:].argmax(-1)


def cache_now(net, cache, toks):
    return cache


def main(spec_):
    name, root = (spec_.split(":") + [None])[:2]
    if root:
        os.environ["PROGRAM_ROOT"] = root
    else:
        os.environ.pop("PROGRAM_ROOT", None)
    c, sd, cfg, toks = v2.i5.setup(name)
    toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(0))[:N_IN]]
    net = v2.Net(sd, cfg); P = v2.PrimProgram(name)
    nbase = net_run(net, toks); pbase = P.run(toks)
    res = dict(model=name, program=P.src, unedited=dict(per_position=round((nbase == pbase).float().mean().item(), 4),
                                                         sequence=round((nbase == pbase).all(-1).float().mean().item(), 4)),
               delete_output_line={}, delete_intermediate_line={})
    # (a) output lines
    for inter in list(P.prims["lm_head"].keys()):
        p_ = inter.activation_name_to_keep
        if p_ == "vocab_bias":
            continue
        old = P.prims["lm_head"][inter]
        P.prims["lm_head"][inter] = AbstractPrimitive(name="predefined_primitive", primitive=ZERO, scaling_factor_primitive=1.0)
        pans = P.run(toks); P.prims["lm_head"][inter] = old
        nans = net_run(net, toks, remove_final=p_)
        res["delete_output_line"][p_] = dict(per_position=round((pans == nans).float().mean().item(), 4),
                                             sequence=round((pans == nans).all(-1).float().mean().item(), 4),
                                             network_change=round((nans != nbase).any(-1).float().mean().item(), 4))
        print(name, "delete output", p_, res["delete_output_line"][p_], flush=True)
    # (b) intermediate lines: set to their average value
    _, cache = net.forward(toks)
    for var in P.variables():
        # program average value (symbolic and numeric), per position
        S.match, S.sym, S.num, S.mode = (lambda s_, vv=var: s_ == vv), {}, {}, "record"
        P.answers(toks); S.mode = None
        if var not in S.sym and var not in S.num:
            continue
        msym = {var: S.sym[var].mean(0, keepdim=True).expand_as(S.sym[var]).clone()} if var in S.sym else {}
        mnum = {var: S.num[var].mean(0, keepdim=True).expand_as(S.num[var]).clone()} if var in S.num else {}
        S.match, S.sym, S.num, S.mode = (lambda s_, vv=var: s_ == vv), msym, mnum, "patch"
        pans = P.answers(toks); S.mode = None
        if var.startswith("attn_output"):
            meanc = net.comp(var, cache).mean(0, keepdim=True)
        else:
            meanc = cache["mlp"][int(var.split("-")[1])].mean(0, keepdim=True)
        nans = net_run(net, toks, set_path=(var, meanc))
        res["delete_intermediate_line"][var] = dict(per_position=round((pans == nans).float().mean().item(), 4),
                                                    sequence=round((pans == nans).all(-1).float().mean().item(), 4),
                                                    network_change=round((nans != nbase).any(-1).float().mean().item(), 4),
                                                    program_change=round((pans != pbase).any(-1).float().mean().item(), 4))
        print(name, "delete line", var, res["delete_intermediate_line"][var], flush=True)
    out = ROOT / "runs" / "E016"
    json.dump(res, open(out / f"delete_{name}{'_' + root if root else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    for s_ in argv:
        main(s_)
