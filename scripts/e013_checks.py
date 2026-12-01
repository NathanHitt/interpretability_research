"""E013 sanity checks + source analysis.
 (1) identity: donor = base must leave program and network unchanged (every variable).
 (2) completeness: in the network, swapping ALL value-source components of a head (+ bias is constant) = head swap.
 (3) for a program aggregate attn_output-l-h-<src>: network change when swapping each SOURCE component of head h,
     and when swapping all sources except <src>.  usage: e013_checks.py <model> <layer> <head>"""
import importlib.util, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v2", ROOT / "scripts" / "e013_levelB_v2.py")
v2 = importlib.util.module_from_spec(spec); argv = sys.argv[1:]; sys.argv = sys.argv[:1]; spec.loader.exec_module(v2)
torch.set_grad_enabled(False)
name, L, H = argv[0], int(argv[1]), int(argv[2])
c, sd, cfg, toks = v2.i5.setup(name)
toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(0))[:2000]]
net = v2.Net(sd, cfg); P = v2.PrimProgram(name)
out = {}
nc, cache = net.forward(toks); pc = P.run(toks)
# (1)
bad = {}
for v in P.variables():
    iv = ("mlp", int(v.split("-")[1])) if v.startswith("mlp") else ("agg", int(v.split("-")[1]), int(v.split("-")[2]), "-".join(v.split("-")[3:]))
    n2 = net.forward(toks, iv, cache)[0]; p2 = P.run(toks, (lambda vv: lambda s: s == vv)(v), toks)
    bad[v] = dict(network_changed=(n2 != nc).any(-1).float().mean().item(), program_changed=(p2 != pc).any(-1).float().mean().item())
out["identity_swap_changes"] = bad
# sources of head (L,H) in the network: wte, wpe, every earlier head's own sources recursively is too many -> use
# first-order sources: wte, wpe, each earlier head output (whole), each earlier MLP
perm = torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(1))
_, dc = net.forward(toks[perm])
def comp_first_order(src, cch):
    T = cch["toks"].shape[1]; p = f"blocks.{L}."
    if src == "wte": vin = sd["embed.W_E"][cch["toks"]]
    elif src == "wpe": vin = sd["pos_embed.W_pos"][:T].expand(cch["toks"].shape[0], -1, -1)
    elif src.startswith("mlp"): vin = cch["mlp"][int(src[4:])]
    else:
        l_, h_ = map(int, src[1:].split("H")); vin = cch["ho"][l_][:, :, h_]
    return cch["A"][L][:, H] @ (vin @ sd[p + "attn.W_V"][H]) @ sd[p + "attn.W_O"][H]
srcs = ["wte", "wpe"] + [f"L{l}H{h}" for l in range(L) for h in range(net.H)] + [f"mlp{l}" for l in range(L)]
srcs = [s if not s.startswith("mlp") else "mlp-" + s[3:] for s in srcs]
def run_with_delta(delta_fn):
    x = net.M.embed(toks)
    for l in range(net.L):
        A, ho = net.attn(l, x)
        if l == L: ho[:, :, H] += delta_fn()
        xm = x + ho.sum(2) + sd[f"blocks.{l}.attn.b_O"]; x = xm + net.mlp(l, xm)
    return net.M.logits(x)[:, 1:].argmax(-1)
per = {}
for s in srcs:
    a = run_with_delta(lambda: comp_first_order(s, dc) - comp_first_order(s, cache))
    per[s] = round((a != nc).any(-1).float().mean().item(), 4)
out["network_change_swapping_each_source_of_head"] = per
allsrc = run_with_delta(lambda: sum(comp_first_order(s, dc) - comp_first_order(s, cache) for s in srcs))
head = net.forward(toks, ("head", L, H), dc)[0]
out["completeness"] = dict(all_sources_swapped_vs_head_swap_mismatch=round((allsrc != head).any(-1).float().mean().item(), 4),
                           head_swap_network_change=round((head != nc).any(-1).float().mean().item(), 4))
json.dump(out, open(ROOT / "runs" / "E013" / f"checks_{name}_L{L}H{H}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
