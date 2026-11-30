"""E012b part 2 (case 14): margins, per-route swap effects, flips by true count, and two counterfactual repairs of the
program's L1H3: (i) replace its output by its mean over inputs; (ii) give it the NETWORK's attention pattern.
Writes runs/E012/spurious14_routes.json."""
import importlib.util, json, math, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb); i5 = lb.i5
torch.set_grad_enabled(False)
c, sd, cfg, toks = i5.setup("14"); M = lb.TLForward(sd, cfg); N = toks.shape[0]
hooked, oa, meta, src = lb.load_program("14"); P = lb.ProgramRunner(hooked, oa, meta)
TEMP = meta["temperature"]
out_ids = torch.tensor(meta["out_idx_to_id"]); W_lm = hooked.model.lm_head.weight[out_ids]
cen = lambda z: z - z.mean(-1, keepdim=True)
margin = lambda z: (lambda t: t[..., 0] - t[..., 1])(z.topk(2, -1).values)
g = torch.Generator().manual_seed(1); perm = torch.randperm(N, generator=g)
idx = torch.randperm(N, generator=g)[:4000]          # random subset (product order is sorted by first token)
T = toks.shape[1]

# network attention of L1H3 on the subset and on donors (for counterfactual ii)
def net_attn(tk):
    x = M.embed(tk); ho = M.heads(0, x); x1 = M.finish_layer(0, x, ho); p1 = "blocks.1."
    q = x1 @ sd[p1 + "attn.W_Q"][3] + sd[p1 + "attn.b_Q"][3]; k = x1 @ sd[p1 + "attn.W_K"][3] + sd[p1 + "attn.b_K"][3]
    s = q @ k.transpose(-1, -2) / math.sqrt(cfg["d_head"])
    if M.causal: s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
    return s.softmax(-1)

force = {}
orig_af = hooked.attention_forward  # ProgramRunner's wrapper; wrap again to override attn weights of L1H3
import types
inner = type(hooked).attention_forward
def af_forced(module, layer=None):
    if layer == 1 and "A" in force:
        # run original computation, then recompute L1H3's output with forced attention
        r = orig_af(module, layer=layer)
        a = hooked.activations
        A = a["attn_weights-1"].clone(); A[:, 3] = 0; A[:, 3, :T, :T] = force["A"]
        # value of L1H3 in the program = attn_output / pattern; recompute via stored value: use V from mlp-0 path
        v_in = hooked.linear_layer_norm(hooked.ln_1[1], a["mlp-0"], hooked.oa_vecs.LN_var[hooked.oa_vecs.to_LN_idx[(1, "v", 3, "mlp-0")]].exp(), bias=False)
        Wc = module.c_attn.weight; sp = module.split_size; hd = module.head_dim
        val = v_in @ Wc[:, 2 * sp + 3 * hd: 2 * sp + 4 * hd]
        out = (A[:, 3] @ val) @ module.c_proj.weight[3 * hd: 4 * hd]
        a["attn_output-1-3-mlp-0"] = out
        return r
    return orig_af(module, layer=layer)
hooked.attention_forward = af_forced

def prog(tk, patch=None, const=None):
    ids, pos = P.layout(tk); P.patch = patch
    if const is not None: P.patch = (1, 3, {"attn_output-1-3-mlp-0": const.expand(tk.shape[0], -1, -1)})
    lg = P.hk(masks=torch.ones((1, 1)), oa_vecs=P.oa, input_ids=ids, position_ids=pos).logits; P.patch = None
    a = P.hk.activations
    routes = {k: cen(a[k] - a[k].mean(-1, keepdim=True))[:, :T] @ W_lm.T for k in ["attn_output-1-3-mlp-0", "mlp-0", "mlp-1"]}
    return lg[:, :T][:, :, out_ids], routes, {k: v.clone() for k, v in a.items() if k.startswith("attn_output-1-3")}

def net(tk, swap_from=None):
    x = M.embed(tk); routes = {}
    for l in range(M.L):
        ho = M.heads(l, x)
        if swap_from is not None and l == 1: ho[:, :, 3] = swap_from
        xm = x + ho.sum(2) + sd[f"blocks.{l}.attn.b_O"]
        mlp = M.act(xm @ sd[f"blocks.{l}.mlp.W_in"] + sd[f"blocks.{l}.mlp.b_in"]) @ sd[f"blocks.{l}.mlp.W_out"] + sd[f"blocks.{l}.mlp.b_out"]
        routes[f"mlp{l}"] = mlp @ sd["unembed.W_U"]
        if l == 1: routes["L1H3"] = ho[:, :, 3] @ sd["unembed.W_U"]
        x = xm + mlp
    return M.logits(x), routes, ho

def swap_flip_program(mode):
    """flip rate of the program under a swap of L1H3 (and L0H3), and agreement with the network, for a program variant"""
    res = {}
    if mode == "forced":
        force["A"] = net_attn(toks[perm[idx]])
    lgd, _, dacts = prog(toks[perm[idx]])
    if mode == "forced":
        force["A"] = net_attn(toks[idx])
    const = None
    if mode == "mean":
        allacts = []
        for i in range(0, N, 4000):
            allacts.append(prog(toks[i:i + 4000])[2]["attn_output-1-3-mlp-0"])
        const = torch.cat(allacts).mean(0, keepdim=True)
    lc, _, _ = prog(toks[idx], const=const)
    ls, _, _ = prog(toks[idx], patch=(1, 3, dacts)) if mode != "mean" else (lc, None, None)
    nc = net(toks[idx])[0]
    res["clean_agreement_with_network"] = round((lc[:, 1:].argmax(-1) == nc[:, 1:].argmax(-1)).all(-1).float().mean().item(), 4)
    res["L1H3_swap_flip_rate"] = round((ls.argmax(-1) != lc.argmax(-1))[:, 1:].any(-1).float().mean().item(), 4)
    force.clear()
    return res

out = {}
lc, rc, _ = prog(toks[idx]); _, _, dacts = prog(toks[perm[idx]]); ls, rs, _ = prog(toks[idx], patch=(1, 3, dacts))
clean_d = i5.clean_head_outputs(M, toks[perm[idx]])[1][:, :, 3]
nc, nrc, _ = net(toks[idx]); ns, nrs, _ = net(toks[idx], swap_from=clean_d)
out["units"] = "network logit units (program logits multiplied by the conversion temperature %.3f)" % TEMP
out["median_margin"] = dict(network=round(margin(nc[:, 1:]).median().item(), 2), program=round(TEMP * margin(lc[:, 1:]).median().item(), 2))
out["median_logit_change_under_L1H3_swap"] = dict(network=round(cen(ns - nc)[:, 1:].norm(dim=-1).median().item(), 2),
                                                  program=round(TEMP * cen(ls - lc)[:, 1:].norm(dim=-1).median().item(), 2))
out["by_route"] = dict(network={k: round(((nrs[k] - nrc[k])[:, 1:]).norm(dim=-1).median().item(), 2) for k in nrc},
                       program={k: round(TEMP * ((rs[k] - rc[k])[:, 1:]).norm(dim=-1).median().item(), 2) for k in rc})
fl = (ls.argmax(-1) != lc.argmax(-1))[:, 1:]
cnt = (toks[idx] == c.token_map.index("a")).cumsum(1)[:, 1:]
out["program_flip_rate_by_count_so_far"] = {int(k): round(fl[cnt == k].float().mean().item(), 3) for k in cnt.unique()}
out["positions_with_count"] = {int(k): int((cnt == k).sum()) for k in cnt.unique()}
na = net_attn(toks[idx])
out["L1H3_attention_on_non_BOS"] = dict(network=round(na[:, 1:, 1:].sum(-1).mean().item(), 4))
_ = prog(toks[idx]); pa = P.hk.activations["attn_weights-1"][:, 3, :T, :T]
out["L1H3_attention_on_non_BOS"]["program"] = round(pa[:, 1:, 1:].sum(-1).mean().item(), 4)
out["counterfactual"] = {"as_decompiled": swap_flip_program("plain"), "L1H3_replaced_by_mean": swap_flip_program("mean"),
                         "L1H3_given_network_attention": swap_flip_program("forced")}
out["network_L1H3_swap_flip_rate"] = round((ns.argmax(-1) != nc.argmax(-1))[:, 1:].any(-1).float().mean().item(), 4)
json.dump(out, open(ROOT / "runs" / "E012" / "spurious14_routes.json", "w"), indent=1)
print(json.dumps(out, indent=1))
