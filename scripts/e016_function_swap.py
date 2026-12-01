"""E016-F: function-swap (code-edit) interventions on readable programs. Replace one attention line's primitive in the
program; in the network, impose the edited program's attention pattern on that head (everything else real). Compare
answers. usage: e016_function_swap.py   (runs the edit list below; env IB_DECOMPILER=prims)"""
import importlib.util, json, math, os, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v2", ROOT / "scripts" / "e013_levelB_v2.py")
v2 = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(v2)
from primitives_classes import AbstractPrimitive  # noqa: E402
from primitives_for_coefficients import ATTENTION_ALL_PRIMITIVES  # noqa: E402
torch.set_grad_enabled(False)
N_IN = 3000
EDITS = {  # model: (program root or None, layer, head, [(label, new primitive name)])
    "24": (None, 0, 0, [("k==q -> k!=q", "neq")]),
    "2": ("P4b", 3, 0, [("mirror 10 -> mirror 9", "posfactor_mirror_9"), ("mirror 10 -> mirror 11", "posfactor_mirror_11"),
                        ("mirror -> previous position", "posfactor_offset_1"), ("mirror -> self", "posfactor_diag")]),
    "13": ("P4b", 0, 1, [("next -> next-but-one", "fwd_offset_2"), ("next -> previous", "second_diag"), ("next -> self", "diag")]),
    "13a": ("P4b", 0, 0, [("numeric (a) -> previous", "second_diag"), ("numeric (a) -> previous, soft x10", "second_diag@10")]),
}
LIB = {p.name: p for p in ATTENTION_ALL_PRIMITIVES}


def net_answers(net, toks, l, h, pattern=None):
    """network answers; if pattern given ([B, T, T]), head (l,h) uses it instead of its own attention"""
    sd = net.sd
    x = net.M.embed(toks)
    for ll in range(net.L):
        A, ho = net.attn(ll, x)
        if pattern is not None and ll == l:
            p = f"blocks.{ll}."
            v = x @ sd[p + "attn.W_V"][h] + sd[p + "attn.b_V"][h]
            ho[:, :, h] = (pattern @ v) @ sd[p + "attn.W_O"][h]
        xm = x + ho.sum(2) + sd[f"blocks.{ll}.attn.b_O"]
        x = xm + net.mlp(ll, xm)
    return net.M.logits(x)[:, 1:].argmax(-1)


def edit(P, l, h, new):
    """replace the single qk interaction of head (l,h) by primitive `new` (name or name@scale); returns the old value"""
    inter = [k for k in P.prims[l][h]]
    assert len(inter) >= 1, (l, h)
    key = [k for k in inter if k.activation_name_to_keep_q is not None][0]
    old = P.prims[l][h][key]
    name, scale = (new.split("@") + [None])[:2]
    sc = float(scale) if scale else (old.scaling_factor_primitive if old is not None and old.scaling_factor_primitive is not None else 1e4)
    P.prims[l][h][key] = AbstractPrimitive(name="predefined_primitive", primitive=LIB[name],
                                           special_primitive=old.special_primitive if old is not None else None,
                                           scaling_factor_primitive=sc)
    return key, old


def main():
    res = {}
    for model, (root, l, h, edits) in EDITS.items():
        name = model.rstrip("a")
        if root:
            os.environ["PROGRAM_ROOT"] = root
        else:
            os.environ.pop("PROGRAM_ROOT", None)
        c, sd, cfg, toks = v2.i5.setup(name)
        toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(0))[:N_IN]]
        net = v2.Net(sd, cfg); P = v2.PrimProgram(name); T = toks.shape[1]
        nbase = net_answers(net, toks, l, h); pbase = P.run(toks)
        rows = {"unedited": dict(agreement=round((nbase == pbase).all(-1).float().mean().item(), 4))}
        for label, new in edits:
            key, old = edit(P, l, h, new)
            pans = P.run(toks)
            A = P.hk.activations[f"attn_weights-{l}"][:, h, :T, :T]
            A = A / A.sum(-1, keepdim=True).clamp_min(1e-9)
            nans = net_answers(net, toks, l, h, A)
            to_bos = (A.argmax(-1)[:, 1:] == 0)                     # answer positions whose edited head points at BOS
            same = (pans == nans)
            rows[label] = dict(agreement=round(same.all(-1).float().mean().item(), 4),
                               per_position=round(same.float().mean().item(), 4),
                               per_position_excl_bos_target=round(same[~to_bos].float().mean().item(), 4) if (~to_bos).any() else None,
                               share_positions_targeting_bos=round(to_bos.float().mean().item(), 4),
                               network_change=round((nans != nbase).any(-1).float().mean().item(), 4),
                               program_change=round((pans != pbase).any(-1).float().mean().item(), 4))
            P.prims[l][h][key] = old
            print(model, label, rows[label], flush=True)
        res[model] = dict(program=P.src, head=f"L{l}H{h}", edits=rows)
    out = ROOT / "runs" / "E016"; out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "function_swap.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
