"""E016 parts E (value interventions) and C (internal agreement) on readable programs (level B v2 machinery, E013).
Scope: aggregate lines reading the token or position embedding directly (attn_output-l-h-wte / -wpe), whose network
counterpart is exact: value c -> (embedding of c) W_V W_O of that head (attention rows sum to 1).
E: set the line to each legal value c (every token / position), at all positions or at one position q; program vs
   network answers (same at every position); also how often the setting changes the network's answer.
C: under each program-head swap (2 donor orders), the line's value (argmax category per position) vs the network's
   aligned path vector decoded to its nearest legal value (max cosine among the value vectors).
Inputs: 2,000 sampled. usage: e016_values.py <model> [...]   (env as E013: IB_DECOMPILER, PROGRAM_ROOT, OUT_TAG)"""
import importlib.util, json, os, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v2", ROOT / "scripts" / "e013_levelB_v2.py")
v2 = importlib.util.module_from_spec(spec); argv = sys.argv[1:]; sys.argv = sys.argv[:1]; spec.loader.exec_module(v2)
torch.set_grad_enabled(False)
S, i5 = v2.S, v2.i5
N_IN = 2000


def prog_value_vector(P, l, h, src, c):
    """numeric activation of program head (l,h) whose value path is `src`, for value c (converted basis)"""
    hk = P.hk; blk = hk.model.transformer.h[l]; attn = blk.attn
    emb = hk.model.transformer.wte.weight if src == "wte" else hk.model.transformer.wpe.weight
    x = emb[c].view(1, 1, -1)
    LN = hk.oa_vecs.LN_var[hk.oa_vecs.to_LN_idx[(l, "v", h, src)]].exp()
    xn = hk.linear_layer_norm(hk.ln_1[l], x, LN, bias=False)
    sp, hd = attn.split_size, attn.head_dim
    return (xn @ attn.c_attn.weight[:, 2 * sp + h * hd: 2 * sp + (h + 1) * hd]) @ attn.c_proj.weight[h * hd:(h + 1) * hd]


def main(name):
    t0 = time.perf_counter()
    c, sd, cfg, toks = i5.setup(name)
    toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(0))[:N_IN]]
    net = v2.Net(sd, cfg); P = v2.PrimProgram(name)
    T = toks.shape[1]
    tl2conv = P.meta["tl_in_to_id"]  # TL token index -> converted id
    aggs = [v for v in P.variables() if v.startswith("attn_output") and v.split("-")[-1] in ("wte", "wpe") and v.count("attn_output") == 1]
    res = dict(model=name, program=P.src, inputs=N_IN, lines=aggs, E={}, C={},
               skipped=[v for v in P.variables() if v not in aggs])
    net_base, ncache = net.forward(toks); prog_base = P.run(toks)
    for var in aggs:
        _, l, h, src = var.split("-"); l, h = int(l), int(h)
        p = f"blocks.{l}."
        if src == "wte":
            values = list(range(len(tl2conv)))                      # TL token indices
            net_vec = lambda cc: sd["embed.W_E"][cc] @ sd[p + "attn.W_V"][h] @ sd[p + "attn.W_O"][h]
            conv = lambda cc: tl2conv[cc]
            ncat = P.hk.model.config.vocab_size
        else:
            values = list(range(T))
            net_vec = lambda cc: sd["pos_embed.W_pos"][cc] @ sd[p + "attn.W_V"][h] @ sd[p + "attn.W_O"][h]
            conv = lambda cc: cc
            ncat = P.hk.model.config.n_positions
        rows = []
        for cc in values:
            for q in [None] + [1, T // 2, T - 1]:
                # network: replace this path's contribution by the value's vector (all positions or position q)
                base_comp = net.comp(var, ncache)
                delta = net_vec(cc).view(1, 1, -1) - base_comp
                if q is not None:
                    m = torch.zeros(1, T, 1); m[0, q] = 1; delta = delta * m
                x = net.M.embed(toks)
                for ll in range(net.L):
                    A, ho = net.attn(ll, x)
                    if ll == l:
                        ho[:, :, h] += delta
                    xm = x + ho.sum(2) + sd[f"blocks.{ll}.attn.b_O"]
                    x = xm + net.mlp(ll, xm)
                nans = net.M.logits(x)[:, 1:].argmax(-1)
                # program: set the variable's symbolic value (one-hot cc) and its numeric activation
                B = toks.shape[0]
                onehot = F.one_hot(torch.tensor(conv(cc)), ncat).float().view(1, 1, -1).expand(B, T + 1, -1).clone()
                numv = prog_value_vector(P, l, h, src, conv(cc)).expand(B, T + 1, -1).clone()
                S.match, S.mode = (lambda s, vv=var: s == vv), "record"
                S.sym, S.num = {}, {}
                P.answers(toks)  # record base values to get shapes and to keep positions not set
                if q is not None:
                    keep_sym, keep_num = S.sym[var].clone(), S.num.get(var)
                    pos_conv = q  # TL position q == converted position q
                    keep_sym[:, pos_conv] = onehot[:, pos_conv]; onehot = keep_sym
                    if keep_num is not None:
                        keep_num = keep_num.clone(); keep_num[:, pos_conv] = numv[:, pos_conv]; numv = keep_num
                S.sym = {var: onehot}; S.num = {var: numv}; S.mode = "patch"
                pans = P.answers(toks); S.mode = None
                rows.append(dict(value=cc, position=q, agreement=(pans == nans).all(-1).float().mean().item(),
                                 network_change=(nans != net_base).any(-1).float().mean().item()))
        ag = torch.tensor([r["agreement"] for r in rows]); chg = torch.tensor([r["network_change"] for r in rows])
        res["E"][var] = dict(n=len(rows), mean=round(ag.mean().item(), 4), worst=round(ag.min().item(), 4),
                             worst_setting=rows[int(ag.argmin())], mean_network_change=round(chg.mean().item(), 4),
                             all_positions_mean=round(sum(r["agreement"] for r in rows if r["position"] is None) / len(values), 4))
        # ---- C: internal agreement under program-head swaps (distribution comparison)
        protos = torch.stack([net_vec(cc) for cc in values])          # [n_values, d]
        conv_idx = torch.tensor([conv(cc) for cc in values])
        g = torch.Generator().manual_seed(3); agree, tvs = [], []
        heads = sorted({(int(x.split("-")[1]), int(x.split("-")[2])) for x in P.variables() if x.startswith("attn_output")})
        for (sl, sh) in heads:
            for _ in range(2):
                perm = torch.randperm(toks.shape[0], generator=g)
                _, dc = net.forward(toks[perm])
                _, swc = net.forward(toks, ("head", sl, sh), dc)
                # network's aligned path under the swap: the donor's own path if the swapped head IS this line's head,
                # otherwise the path recomputed in the swapped network
                comp = net.comp(var, dc) if (sl, sh) == (l, h) else net.comp(var, swc)
                coef = torch.linalg.lstsq(protos.T.unsqueeze(0).expand(comp.shape[0], -1, -1), comp.transpose(1, 2)).solution
                coef = coef.transpose(1, 2).clamp_min(0)                    # [B, T, n_values]
                ndist = coef / coef.sum(-1, keepdim=True).clamp_min(1e-9)
                # program value of the line under the same swap
                # program value of the line under the same swap: run the swapped program and capture the line
                S.capture, S.captured = var, None
                P.run(toks, (lambda s_, pre=f"attn_output-{sl}-{sh}-": s_.startswith(pre)), toks[perm])
                val = S.captured; S.capture = None
                if (sl, sh) == (l, h):  # the line itself was swapped: its value is the donor's (captured on the donor pass)
                    S.capture, S.captured = var, None; P.run(toks[perm]); val = S.captured; S.capture = None
                if val is None:
                    continue
                pd = val[:, :T][..., conv_idx]
                pd = pd / pd.sum(-1, keepdim=True).clamp_min(1e-9)
                agree.append((pd.argmax(-1) == ndist.argmax(-1)).float().mean().item())
                tvs.append((0.5 * (pd - ndist).abs().sum(-1)).mean().item())
        res["C"][var] = dict(n=len(agree), argmax_agreement_mean=round(sum(agree) / max(len(agree), 1), 4),
                             argmax_agreement_worst=round(min(agree), 4) if agree else None,
                             total_variation_mean=round(sum(tvs) / max(len(tvs), 1), 4))
        print(var, "E", res["E"][var]["mean"], res["E"][var]["worst"], "C", res["C"][var], flush=True)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    out = ROOT / "runs" / "E016"; out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"values_{name}{os.environ.get('OUT_TAG', '')}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("E", "C")}), flush=True)


if __name__ == "__main__":
    for nm in argv:
        main(nm)
