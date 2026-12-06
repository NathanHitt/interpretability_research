"""V1-IIT: intervention-aware fitting of a v1 program's free parameters (stand-in constants, query biases).
Loss = KL(program || network) on answer positions under: clean, swap of each program head, deletion (average value)
of each line. Held out: deletion of each output term; value interventions on aggregates over wte (all categories).
usage: python scripts/v1_interv_fit.py <model> [--steps 300] [--lr 0.01]   (program = runs/V1/<model>/fit)"""
import argparse, math, copy, importlib.util, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--lr", type=float, default=0.01); ap.add_argument("--batch", type=int, default=256)
a = ap.parse_args()
OUTD = Path(os.environ["V1_OUT"]) if os.environ.get("V1_OUT") else ROOT / "runs" / "V1" / a.model
os.environ["PROGRAM_DIR"] = str(OUTD / "fit")
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb)
i5 = lb.i5
from ibdecomp.path_relevance import PAT  # noqa: E402
torch.set_num_threads(int(os.environ.get("IB_THREADS", "4")))

name = a.model
c, sd, cfgm, toks = i5.setup(name)
N = toks.shape[0]
hk, oa, meta, src = lb.load_program(name)
P = lb.ProgramRunner(hk, oa, meta)
M = lb.TLForward(sd, cfgm)
out_ids = P.out_ids
pcfg = hk.config
heads = sorted({(l, h) for l in range(M.L) for h in range(M.H) for t in ("v", "qk", "k") if pcfg[l][t].get(h)})
lines = sorted({f"attn_output-{l}-{h}-{s}" for (l, h) in heads for s in pcfg[l]["v"].get(h, [])} |
               {f"mlp-{l}" for l in range(M.L) if pcfg[l]["mlp"]})
outputs = list(pcfg["lm_head"])
# q / k input paths per program head (2026-12-01): deleting one (its constant mean over inputs AND positions, so position
# paths are testable too) for that head's query or key only. Paths that feed attention were otherwise never intervened on.
QK_TESTS = os.environ.get("QK_TESTS", "1") == "1"
qk_paths = sorted({("q", l, h, q_) for (l, h) in heads for q_, _ in pcfg[l]["qk"].get(h, [])} |
                  {("k", l, h, k_) for (l, h) in heads for _, k_ in pcfg[l]["qk"].get(h, [])} |
                  {("k", l, h, k_) for (l, h) in heads for k_ in pcfg[l]["k"].get(h, [])}) if QK_TESTS else []

# ---- extra patching for MLP lines and output terms: edit hk.activations right before the lm_head hook reads them
pre = dict(patch={})
USE_SCALES = os.environ.get("SCALES", "1") == "1"
log_scale = {k: torch.zeros(()) for k in outputs}          # per-output-term scale = exp(log_scale), starts at 1
raw = {}


def _pre_hook(m, i):
    for k in list(hk.activations):
        if k.startswith("mlp-"):
            raw[k] = hk.activations[k]
    for k, v in pre["patch"].items():
        if k in hk.activations:
            hk.activations[k] = v.expand_as(hk.activations[k])
    if USE_SCALES:
        for k in outputs:
            if k in hk.activations:
                hk.activations[k] = hk.activations[k] * log_scale[k].exp()
    return None


hk.model.lm_head.register_forward_pre_hook(_pre_hook)

# ---- intermediate line weights: MLP l reads exp(w) * (input path); other consumers (unembedding) see the raw path
FIT_INTER = os.environ.get("FIT_INTER") == "1"
inter_scale = {(l, src): torch.zeros(()) for l in range(M.L) for src in pcfg[l]["mlp"]}
_saved_in = {}


def _mlp_pre(layer):
    def f(m, i):
        if not FIT_INTER:
            return None
        for (l_, src), w in inter_scale.items():
            if l_ == layer and src in hk.activations:
                _saved_in[src] = hk.activations[src]
                hk.activations[src] = hk.activations[src] * w.exp()
        return None
    return f


mlp_patch = {}          # {"mlp-l": value}: replaces the MLP line for ALL its consumers (line deletion)


def _mlp_post(layer):
    def f(m, i, o):
        for src, v in _saved_in.items():
            hk.activations[src] = v
        _saved_in.clear()
        k = f"mlp-{layer}"
        if k in mlp_patch and k in hk.activations:
            hk.activations[k] = mlp_patch[k].expand_as(hk.activations[k])
        return None
    return f


for l_ in sorted({l for l in range(M.L) if pcfg[l]["mlp"]}):
    hk.model.transformer.h[l_].mlp.register_forward_pre_hook(_mlp_pre(l_))
    hk.model.transformer.h[l_].mlp.register_forward_hook(_mlp_post(l_))   # registered after mlp_hook -> runs after it


QK = dict(patch=None)            # (side, l, h, path, value): that head's q (or k) reads `value` instead of the path
_af_inner = hk.attention_forward


def _af_qk(module, layer=None):
    pt = QK["patch"]
    if pt is None or pt[1] != layer:
        return _af_inner(module, layer=layer)
    side, l, h, p, val = pt
    alias = f"__{side}{h}_{p}"
    acts, cf, mp, qb = hk.activations, hk.config[l], hk.mapping_to_param_idx, hk.oa_vecs.to_q_bias
    acts[alias] = val.expand_as(acts[p])
    old_qk, old_k = list(cf["qk"][h]), list(cf["k"][h])
    if side == "q":
        cf["qk"][h] = [(alias, k_) if q_ == p else (q_, k_) for q_, k_ in old_qk]
    else:
        cf["qk"][h] = [(q_, alias) if k_ == p else (q_, k_) for q_, k_ in old_qk]
        cf["k"][h] = [alias if k_ == p else k_ for k_ in old_k]
    for q_, k_ in old_qk:
        na = (alias, k_) if side == "q" and q_ == p else ((q_, alias) if side == "k" and k_ == p else None)
        if na:
            mp[(l, h, na)] = mp[(l, h, (q_, k_))]
    if side == "k" and p in old_k:
        mp[(l, h, alias)] = mp[(l, h, p)]; qb[(l, h, alias)] = qb[(l, h, p)]
    try:
        return _af_inner(module, layer=layer)
    finally:
        cf["qk"][h], cf["k"][h] = old_qk, old_k; acts.pop(alias, None)


VAL = dict(patch=None)     # (l, h, u_bos, u_c): head output on the wte line := a_BOS u(BOS) + (1 - a_BOS) u(c)


def _af_val(module, layer=None):
    r = _af_qk(module, layer=layer)
    pt = VAL["patch"]
    if pt is not None and pt[0] == layer and hk.activation_name_to_keep[pt[1]] == "wte":
        l, h, ub, uc = pt
        w = hk.activations[f"attn_weights-{l}"][:, h, :, 0:1]          # program's attention on BOS (position 0)
        hk.activations[f"attn_output-{l}-{h}-wte"] = w * ub + (1 - w) * uc
    return r


hk.attention_forward = _af_val


def prog_logits(tk, patch_heads=None, patch_pre=None, patch_mlp=None):
    ids, pos = P.layout(tk)
    P.patch = patch_heads; pre["patch"] = patch_pre or {}; mlp_patch.clear(); mlp_patch.update(patch_mlp or {})
    lg = hk(masks=torch.ones((1, 1)), oa_vecs=oa, input_ids=ids, position_ids=pos).logits
    P.patch = None; pre["patch"] = {}; mlp_patch.clear()
    n = tk.shape[1] - 1
    return lg[:, 1:n + 1][:, :, out_ids]


def prog_record(tk):
    with torch.no_grad():
        P.record = {}
        ids, pos = P.layout(tk)
        hk(masks=torch.ones((1, 1)), oa_vecs=oa, input_ids=ids, position_ids=pos)
        rec = dict(P.record); P.record = None
        rec.update({k: v.detach().clone() for k, v in raw.items()})          # unscaled, unpatched MLP outputs
    return rec


# ---- network side (TL, exact)
def comp_net(path, A, mlp, tk):
    nodes = PAT.findall(path); last = nodes[-1]; T = tk.shape[1]
    v = sd["embed.W_E"][tk] if last == "wte" else (sd["pos_embed.W_pos"][:T].expand(tk.shape[0], -1, -1) if last == "wpe" else mlp[int(last[4:])])
    for nd in reversed(nodes[:-1]):
        _, l_, h_ = nd.split("-"); l_, h_ = int(l_), int(h_)
        v = A[l_][:, h_] @ (v @ sd[f"blocks.{l_}.attn.W_V"][h_]) @ sd[f"blocks.{l_}.attn.W_O"][h_]
    return v


@torch.no_grad()
def net_logits(tk, iv=None, donor=None, mean_line=None, value_vec=None):
    x = M.embed(tk); A, mlp, hos = {}, {}, {}
    for l in range(M.L):
        q_ = []
        ho_list, A_l = [], []
        for h in range(M.H):
            p = f"blocks.{l}."
            xq = xk = x
            if iv and iv[0] in ("delete_q", "delete_k") and iv[1] == l and iv[2] == h:
                d_ = mean_line - comp_net(iv[3], A, mlp, tk)
                if iv[0] == "delete_q":
                    xq = x + d_
                else:
                    xk = x + d_
            q = xq @ sd[p + "attn.W_Q"][h] + sd[p + "attn.b_Q"][h]; k = xk @ sd[p + "attn.W_K"][h] + sd[p + "attn.b_K"][h]
            v = x @ sd[p + "attn.W_V"][h] + sd[p + "attn.b_V"][h]
            s = q @ k.transpose(-1, -2) / cfgm["d_head"] ** 0.5
            if M.causal:
                T = x.shape[1]; s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
            Ah = s.softmax(-1); A_l.append(Ah); ho_list.append((Ah @ v) @ sd[p + "attn.W_O"][h])
        A[l] = torch.stack(A_l, 1); ho = torch.stack(ho_list, 2); hos[l] = ho.clone()
        if iv and iv[0] == "swap" and iv[1] == l:
            ho[:, :, iv[2]] = donor["ho"][l][:, :, iv[2]]
        if iv and iv[0] in ("delete_line", "value") and iv[1].startswith("attn_output") and int(iv[1].split("-")[1]) == l:
            h_ = int(iv[1].split("-")[2]); cur = comp_net(iv[1], A, mlp, tk)
            if iv[0] == "delete_line":
                new = mean_line
            else:                                    # value_vec = (u(BOS), u(c)); keep the head's attention on BOS
                w = A[l][:, h_, :, 0:1]; new = w * value_vec[0] + (1 - w) * value_vec[1]
            ho[:, :, h_] += new - cur
        xm = x + ho.sum(2) + sd[f"blocks.{l}.attn.b_O"]
        m = M.act(xm @ sd[f"blocks.{l}.mlp.W_in"] + sd[f"blocks.{l}.mlp.b_in"]) @ sd[f"blocks.{l}.mlp.W_out"] + sd[f"blocks.{l}.mlp.b_out"]
        if iv and iv[0] == "delete_line" and iv[1] == f"mlp-{l}":
            m = mean_line.expand_as(m)
        mlp[l] = m; x = xm + m
    if iv and iv[0] == "delete_output":
        x = x - comp_net(iv[1], A, mlp, tk)
    return M.logits(x)[:, 1:], dict(ho=hos, A=A, mlp=mlp)


# ---- network means of lines (clean), program means of lines (clean)
with torch.no_grad():
    _, full = net_logits(toks)
    net_mean = {v: (comp_net(v, full["A"], full["mlp"], toks) if v.startswith("attn") else full["mlp"][int(v[4:])]).mean(0, keepdim=True) for v in lines}


    net_qk_mean = {p_: comp_net(p_, full["A"], full["mlp"], toks).mean((0, 1), keepdim=True) for p_ in {x_[3] for x_ in qk_paths}}
_prog_qk_mean = {}


@torch.no_grad()
def prog_qk_mean(p):
    """program's constant for a q / k input path: its clean mean over inputs and positions (program activations)"""
    if not _prog_qk_mean:
        tk = toks[torch.randperm(N, generator=torch.Generator().manual_seed(5))[:1000]]
        ids, pos = P.layout(tk); n = tk.shape[1]
        hk(masks=torch.ones((1, 1)), oa_vecs=oa, input_ids=ids, position_ids=pos)
        for p_ in {x_[3] for x_ in qk_paths}:
            _prog_qk_mean[p_] = hk.activations[p_][:, :n].mean((0, 1), keepdim=True).clone()   # real positions only
    return _prog_qk_mean[p]


TRAIN_OUTPUTS = os.environ.get("TRAIN_OUTPUTS") == "1"     # variant B: output-term deletions also trained on


INPUT_TOKENS = sorted(set(toks[:, 1:].flatten().tolist()))     # real input values (not BOS / PAD)
BOS = int(toks[0, 0])


def interventions(train=True):
    ivs = [("clean",)] + [("swap", l, h) for (l, h) in heads] + [("delete_line", v) for v in lines]
    ivs += [("delete_" + sd_, l, h, p) for sd_, l, h, p in qk_paths]
    if not train or TRAIN_OUTPUTS:
        ivs += [("delete_output", p) for p in outputs]
    if not train:
        for v in lines:
            if v.startswith("attn") and v.count("attn_output") == 1 and v.endswith("-wte"):
                ivs += [("value", v, cc) for cc in INPUT_TOKENS]
    return ivs


def run_iv(tk, iv, perm):
    """(program logits, network logits) for intervention iv on batch tk (donors = tk[perm])"""
    kind = iv[0]
    if kind == "clean":
        return prog_logits(tk), net_logits(tk)[0]
    if kind == "swap":
        l, h = iv[1], iv[2]
        drec = prog_record(tk[perm]); _, dnet = net_logits(tk[perm])
        dv = {k: v_ for k, v_ in drec.items() if k.startswith(f"attn_output-{l}-{h}-")}
        return prog_logits(tk, patch_heads=[(l, h, dv)]), net_logits(tk, iv=("swap", l, h), donor=dnet)[0]
    if kind in ("delete_q", "delete_k"):
        QK["patch"] = (kind[-1], iv[1], iv[2], iv[3], prog_qk_mean(iv[3]))
        try:
            pl = prog_logits(tk)
        finally:
            QK["patch"] = None
        return pl, net_logits(tk, iv=iv, mean_line=net_qk_mean[iv[3]])[0]
    if kind == "delete_line":
        v = iv[1]
        rec = prog_record(tk)
        pm = rec[v].mean(0, keepdim=True)
        if v.startswith("attn"):
            l, h = int(v.split("-")[1]), int(v.split("-")[2])
            pl = prog_logits(tk, patch_heads=[(l, h, {v: pm})])
        else:
            pl = prog_logits(tk, patch_mlp={v: pm})
        return pl, net_logits(tk, iv=("delete_line", v), mean_line=net_mean[v])[0]
    if kind == "delete_output":
        p = iv[1]
        rec = prog_record(tk)
        key = p if p in rec else None
        zero = torch.zeros(1, 1, hk.model.config.n_embd)
        if p.startswith("attn") and p.count("attn_output") == 1:
            l, h = int(p.split("-")[1]), int(p.split("-")[2])
            # removing the term from the output = zeroing that activation only where the unembedding reads it:
            pl = prog_logits(tk, patch_pre={p: zero})
        else:
            pl = prog_logits(tk, patch_pre={p: zero})
        return pl, net_logits(tk, iv=("delete_output", p))[0]
    if kind == "value":
        v, cc = iv[1], iv[2]
        l, h = int(v.split("-")[1]), int(v.split("-")[2])
        at = hk.model.transformer.h[l].attn
        LN = hk.oa_vecs.LN_var[hk.oa_vecs.to_LN_idx[(l, "v", h, "wte")]].exp()
        sp, hd = at.split_size, at.head_dim

        def pu(t):     # program: token t's value vector on this line (LN -> V -> O)
            x_ = hk.model.transformer.wte.weight[meta["tl_in_to_id"][t]].view(1, 1, -1)
            xn = hk.linear_layer_norm(hk.ln_1[l], x_, LN, bias=False)
            return ((xn @ at.c_attn.weight[:, 2 * sp + h * hd: 2 * sp + (h + 1) * hd]) @ at.c_proj.weight[h * hd:(h + 1) * hd]).detach()

        def nu(t):     # network: token t's value vector on this line
            return (sd["embed.W_E"][t] @ sd[f"blocks.{l}.attn.W_V"][h] @ sd[f"blocks.{l}.attn.W_O"][h]).view(1, 1, -1)
        VAL["patch"] = (l, h, pu(BOS), pu(cc))
        try:
            pl = prog_logits(tk)
        finally:
            VAL["patch"] = None
        return pl, net_logits(tk, iv=("value", v), value_vec=(nu(BOS), nu(cc)))[0]


EVAL_IDX = torch.randperm(N, generator=torch.Generator().manual_seed(42))[:3000]
_mask = torch.ones(N, dtype=torch.bool); _mask[EVAL_IDX] = False
FIT_IDX = torch.arange(N)[_mask]                     # fitting never sees the certification inputs


@torch.no_grad()
def evaluate(n_eval=3000):
    idx = EVAL_IDX[:n_eval]
    tk = toks[idx]; perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(43))
    out = {}
    for iv in interventions(train=False):
        pl, nl = run_iv(tk, iv, perm)
        out[" ".join(map(str, iv))] = round((pl.argmax(-1) == nl.argmax(-1)).float().mean().item(), 4)
    return out


t0 = time.perf_counter()
if os.environ.get("ATT_DIAG"):        # program vs network attention of each program head, clean and under q / k tests
    with torch.no_grad():
        tk = toks[torch.randperm(N, generator=torch.Generator().manual_seed(42))[:2000]]; T = tk.shape[1]
        for iv in [("clean",)] + [("delete_" + sd_, l, h, p_) for sd_, l, h, p_ in qk_paths]:
            if iv[0] == "clean":
                prog_logits(tk); _, nf = net_logits(tk)
            else:
                QK["patch"] = (iv[0][-1], iv[1], iv[2], iv[3], prog_qk_mean(iv[3]))
                try:
                    prog_logits(tk)
                finally:
                    QK["patch"] = None
                _, nf = net_logits(tk, iv=iv, mean_line=net_qk_mean[iv[3]])
            row = {}
            for (l, h) in heads:
                pa = hk.activations[f"attn_weights-{l}"][:, h, :T, :T]; na = nf["A"][l][:, h]
                row[f"L{l}H{h}"] = round(((pa - na).abs().sum(-1) / 2)[:, 1:].mean().item(), 3)
            print(" ".join(map(str, iv)), "attention TV prog vs net:", row, flush=True)
    sys.exit(0)
if os.environ.get("DIAG"):
    with torch.no_grad():
        idx = torch.randperm(N, generator=torch.Generator().manual_seed(42))[:3000]
        tk = toks[idx]; perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(43))
        for iv in interventions(train=False):
            pl, nl = run_iv(tk, iv, perm)
            kl = F.kl_div(F.log_softmax(pl, -1), F.log_softmax(nl, -1), log_target=True, reduction="batchmean").item()
            pa, na = pl.argmax(-1).flatten(), nl.argmax(-1).flatten()
            print(" ".join(map(str, iv)), "KL", round(kl, 3), "prog answers", torch.bincount(pa, minlength=pl.shape[-1]).tolist(),
                  "net answers", torch.bincount(na, minlength=nl.shape[-1]).tolist(), flush=True)
    sys.exit(0)
if os.environ.get("LPG"):
    # ===== General intervention-aware output fit + ceiling check (decompiler v1, step S3'; design: experiment_log V1-IIT)
    # Program logits under any test t are exactly linear in per-output-term weights s_k and a logit-space constant dc:
    #     logits_t = sum_k s_k * L_k,t + L0_t + dc        (L_k,t = term k's contribution; L0_t = everything constant)
    # 1. fit (s, dc) by an exact LP (HiGHS; min hinge slack, each test weighted equally) on FIT inputs, over all tests
    #    except value settings;
    # 2. certify on held-out EVAL inputs;
    # 3. per failing test, the CEILING: best agreement of ANY readout of the program's output-term values (+ position),
    #    i.e. majority network answer within groups of equal (rounded) term values. ceiling < TOL -> missing information
    #    (structure / repair); ceiling >= TOL -> refittable (line functions).
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    USE_SCALES = False
    TOL = 0.9
    terms = [k for k in outputs]
    C = len(out_ids)
    z = torch.zeros(1, 1, hk.model.config.n_embd)
    orig_prog = prog_logits
    DEC = {}

    LNV = oa.LN_var[oa.to_LN_idx[("lm_head",)]].exp() if ("lm_head",) in getattr(oa, "to_LN_idx", {}) else None

    def term_logits(a):
        """logit contribution of one output-term activation: the unembedding is linear after the linearised LN"""
        x = hk.linear_layer_norm(hk.ln_f, a, LNV) if LNV is not None else a
        n = tk_len[0] - 1
        return F.linear(x, hk.model.lm_head.weight)[:, 1:n + 1][:, :, out_ids]   # NOT lm_head(): its hook ignores the input

    tk_len = [0]

    def prog_logits(tk, patch_heads=None, patch_pre=None, patch_mlp=None):  # noqa: F811  (decomposing wrapper, 2 passes)
        base = dict(patch_pre or {}); tk_len[0] = tk.shape[1]
        L = orig_prog(tk, patch_heads, base, patch_mlp)
        acts = {k: hk.activations[k].clone() for k in terms}        # as the unembedding read them (patches applied)
        L0 = orig_prog(tk, patch_heads, {**base, **{k: z for k in terms}}, patch_mlp)
        parts = [term_logits(acts[k]) for k in terms]
        DEC["parts"], DEC["L0"] = parts, L0
        DEC["lin_err"] = (sum(parts) + L0 - L).abs().max().item()
        return L

    def collect(idx_set, n):
        idx = idx_set[torch.randperm(len(idx_set), generator=torch.Generator().manual_seed(7))[:n]]
        tk = toks[idx]; perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(8))
        data, lin = {}, 0.0
        with torch.no_grad():
            for iv in interventions(train=False):
                _, nl = run_iv(tk, iv, perm)
                nb, npos = nl.shape[:2]
                Ls = np.stack([p_.reshape(-1, C).numpy() for p_ in DEC["parts"]], 0)            # K x R x C
                pos = np.tile(np.arange(npos), nb)
                data[" ".join(map(str, iv))] = (Ls, DEC["L0"].reshape(-1, C).numpy(), nl.argmax(-1).reshape(-1).numpy(), pos)
                lin = max(lin, DEC["lin_err"])
        return data, lin

    n_fit = int(os.environ.get("LP_N", "200")); n_ev = int(os.environ.get("EVAL_N", "1000"))
    fit_data, lin1 = collect(FIT_IDX, n_fit)
    ev_data, lin2 = collect(EVAL_IDX, n_ev)
    print("linearity error (max):", round(max(lin1, lin2), 6), flush=True)
    K = len(terms)

    SMAX = float(os.environ["S_MAX"]) if os.environ.get("S_MAX") else None
    FIT_VALUES = os.environ.get("FIT_VALUES") == "1"

    def solve(tests, margin=float(os.environ.get("MARGIN", "0.1"))):
        rows, cols, vals, b, wts = [], [], [], [], []
        r = 0
        for t in tests:
            Ls, L0, y, _ = fit_data[t]
            n_rows_t = len(y) * (C - 1)
            for i in range(len(y)):
                for j in range(C):
                    if j == y[i]:
                        continue
                    for k in range(K):
                        rows.append(r); cols.append(k); vals.append(-(Ls[k, i, y[i]] - Ls[k, i, j]))
                    rows += [r, r, r]; cols += [K + y[i], K + j, K + C + r]; vals += [-1.0, 1.0, -1.0]
                    b.append((L0[i, y[i]] - L0[i, j]) - margin); wts.append(1.0 / n_rows_t); r += 1
        nv = K + C + r
        A = coo_matrix((vals, (rows, cols)), shape=(r, nv))
        cost = np.r_[np.zeros(K + C), np.array(wts)]
        bounds = [(0, SMAX)] * K + [(None, None)] * C + [(0, None)] * r     # SMAX: cap on output-term scales (env S_MAX)
        sol = linprog(cost, A_ub=A, b_ub=np.array(b), bounds=bounds, method="highs")
        if sol.x is None:
            print("LP failed:", sol.status, sol.message, flush=True); return np.r_[np.ones(K), np.zeros(C)]
        return sol.x[:K + C]

    def agree(x, data, t):
        Ls, L0, y, _ = data[t]
        lg = np.tensordot(x[:K], Ls, 1) + L0 + x[K:][None]
        return round(float((lg.argmax(-1) == y).mean()), 4)

    def ceiling(data, t, q=float(os.environ.get("CEIL_Q", "0.25"))):
        """majority network answer within groups of equal (position, rounded term contributions); returns (ceiling,
        mean group size). Rounding: q x the std of each term's contribution in this test."""
        Ls, _, y, pos = data[t]
        keys = [pos]
        for k in range(K):
            sd_ = Ls[k].std() + 1e-9
            keys.append(np.round(Ls[k] / (q * sd_)).astype(np.int64))
        flat = np.concatenate([kk.reshape(len(y), -1) for kk in keys], 1)
        _, inv = np.unique(flat, axis=0, return_inverse=True)
        best = 0
        for g in np.unique(inv):
            best += np.bincount(y[inv == g]).max()
        return round(float(best / len(y)), 4), round(float(len(y) / (inv.max() + 1)), 1)

    tests_all = list(fit_data)
    fit_tests = [t for t in tests_all if FIT_VALUES or not t.startswith("value")]   # FIT_VALUES=1: value settings fitted too
    ident = np.r_[np.ones(K), np.zeros(C)]
    x = solve(fit_tests)
    report = {}
    for t in tests_all:
        before, after = agree(ident, ev_data, t), agree(x, ev_data, t)
        row = dict(before=before, after=after, fitted=(t in fit_tests))
        _y, _pos = ev_data[t][2], ev_data[t][3]
        row["answer_patterns"] = int(len(np.unique(_y.reshape(-1, int(_pos.max()) + 1), axis=0)))   # distinct network answer vectors = effective observations
        kind = t.split()[0]
        row["state"] = {"clean": "realisable", "swap": "realisable", "delete_line": "mean-ablation (unrealisable)",
                        "delete_q": "constant replacement (q input)", "delete_k": "constant replacement (k input)",
                        "delete_output": "edit (term removed)", "value": "value setting"}[kind]
        if after < TOL:
            c_, gsz = ceiling(ev_data, t)
            row.update(ceiling=c_, ceiling_group_size=gsz,
                       diagnosis=("ceiling uninformative (groups too small)" if gsz < 5 else
                                  ("missing information -> structure (repair) or scope" if c_ < TOL else "refittable -> line functions")))
        report[t] = row
    res = dict(model=name, terms=terms, weights={k: round(float(v), 4) for k, v in zip(terms, x[:K])},
               dc=[round(float(v), 4) for v in x[K:]], n_fit=n_fit, n_eval=n_ev, tol=TOL, s_max=SMAX, fit_values=FIT_VALUES,
               passing_after=sum(r_["after"] >= TOL for r_ in report.values()), n_tests=len(report), tests=report)
    json.dump(res, open(OUTD / f"iit_fit{os.environ.get('LPG_TAG', '')}.json", "w"), indent=1)
    print("weights", res["weights"], "dc", res["dc"], flush=True)
    for t, r_ in report.items():
        print(f"  {t:45s} {r_['before']:.3f} -> {r_['after']:.3f}" + ("" if r_["fitted"] else "  (not fitted)") +
              (f"  ceiling {r_['ceiling']} (grp {r_['ceiling_group_size']}): {r_['diagnosis']}" if "diagnosis" in r_ else ""), flush=True)
    sys.exit(0)
if os.environ.get("LP"):
    # Exact feasibility: with stand-ins / q bias fixed, program logits under test t are
    #   s_a * La_t + s_m * Lm_t + L0_t + dc      (linear in the scales and in a logit-space constant shift dc)
    # Solve min sum(hinge slack) s.t. target logit beats each other logit by MARGIN, over chosen tests (scipy HiGHS).
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    USE_SCALES = False
    assert len(outputs) == 2
    ta, tm = outputs  # attn term, mlp term (sorted order: attn_output... < mlp-0)
    orig_prog = prog_logits
    DEC = {}

    def prog_logits(tk, patch_heads=None, patch_pre=None, patch_mlp=None):  # noqa: F811  (decomposing wrapper)
        base = dict(patch_pre or {}); z = torch.zeros(1, 1, hk.model.config.n_embd)
        L = orig_prog(tk, patch_heads, base, patch_mlp)
        Lna = orig_prog(tk, patch_heads, {**base, ta: z}, patch_mlp); Lnm = orig_prog(tk, patch_heads, {**base, tm: z}, patch_mlp)
        L0 = orig_prog(tk, patch_heads, {**base, ta: z, tm: z}, patch_mlp)
        DEC["La"], DEC["Lm"], DEC["L0"] = L - Lna, L - Lnm, L0
        DEC["lin_err"] = (L - (L - Lna) - (L - Lnm) - L0 + L0).abs().max().item() if False else ((L - Lna) + (L - Lnm) + L0 - L).abs().max().item()
        return L

    n_in = int(os.environ.get("LP_N", "300"))
    idx = torch.randperm(N, generator=torch.Generator().manual_seed(42))[:n_in]
    tk = toks[idx]; perm = torch.randperm(n_in, generator=torch.Generator().manual_seed(43))
    data = {}
    with torch.no_grad():
        for iv in interventions(train=False):
            pl, nl = run_iv(tk, iv, perm)
            data[" ".join(map(str, iv))] = (DEC["La"].reshape(-1, 3).numpy(), DEC["Lm"].reshape(-1, 3).numpy(),
                                            DEC["L0"].reshape(-1, 3).numpy(), nl.argmax(-1).reshape(-1).numpy())
            print(" ".join(map(str, iv)), "linearity err", round(DEC["lin_err"], 5), flush=True)

    def solve(tests, margin=0.1):
        rows, cols, vals, b = [], [], [], []
        r = 0
        for t in tests:
            La, Lm, L0, y = data[t]
            for i in range(len(y)):
                for j in range(3):
                    if j == y[i]:
                        continue
                    # -(s_a*dLa + s_m*dLm + dc_y - dc_j) - slack <= dL0 - margin
                    for cidx, v in ((0, -(La[i, y[i]] - La[i, j])), (1, -(Lm[i, y[i]] - Lm[i, j])), (2 + y[i], -1.0), (2 + j, 1.0), (5 + r, -1.0)):
                        rows.append(r); cols.append(cidx); vals.append(v)
                    b.append((L0[i, y[i]] - L0[i, j]) - margin); r += 1
        nv = 5 + r
        A = coo_matrix((vals, (rows, cols)), shape=(r, nv))
        cost = np.r_[0, 0, 0, 0, 0, np.ones(r)]
        bounds = [(0, None), (0, None), (None, None), (None, None), (None, None)] + [(0, None)] * r
        sol = linprog(cost, A_ub=A, b_ub=np.array(b), bounds=bounds, method="highs")
        return sol.x[:5]

    def agree(x, t):
        La, Lm, L0, y = data[t]
        lg = x[0] * La + x[1] * Lm + L0 + x[2:5][None]
        return round(float((lg.argmax(-1) == y).mean()), 4)

    if os.environ.get("LP2"):
        # MLP0 as a FREE TABLE: MLP0 reads only a1, so its output (in logit space) is T[cell(a1)], one 3-vector per distinct
        # a1 value, plus one per position for the off-grid input "mean a1" (delete line a1). Everything is linear in
        # (s_a, dc, T) -> exact LP: does ANY MLP0 function + scale + constant satisfy all realisable tests?
        with torch.no_grad():
            a1 = prog_record(tk)[ta]; a1d = a1[perm]
        B, T_ = a1.shape[:2]
        key = lambda v: tuple((v * 1e3).round().int().tolist())
        cells = {}
        cid = lambda v: cells.setdefault(key(v), len(cells))
        n_ans = tk.shape[1] - 1                            # program answer positions = layout positions 1..n_ans
        c_clean = torch.tensor([[cid(a1[i, p]) for p in range(1, n_ans + 1)] for i in range(B)])
        c_donor = torch.tensor([[cid(a1d[i, p]) for p in range(1, n_ans + 1)] for i in range(B)])
        nU = len(cells)
        print("distinct a1 values (cells):", nU, flush=True)
        n_pos = n_ans
        mean_cell = lambda p: nU + p                       # "MLP0(mean a1)" at answer position p
        nT = nU + n_pos
        freq = torch.zeros(n_pos, nU)
        for p in range(n_pos):
            freq[p] = torch.bincount(c_clean[:, p], minlength=nU).float() / B

        def mlp_coeffs(t):
            """per (input, answer position): dict {table cell: weight} of MLP0's contribution under test t"""
            out = []
            for i in range(B):
                for p in range(n_pos):
                    if t in ("clean", "delete_output " + ta):
                        out.append({int(c_clean[i, p]): 1.0})
                    elif t.startswith("swap"):
                        out.append({int(c_donor[i, p]): 1.0})
                    elif t == "delete_line " + ta:
                        out.append({mean_cell(p): 1.0})
                    elif t == "delete_line " + tm:
                        out.append({u: float(w) for u, w in enumerate(freq[p]) if w > 0})
                    elif t == "delete_output " + tm:
                        out.append({})
            return out

        realis = [t for t in data if not t.startswith("value")]
        # La/L0 per test reshape to (B*n_pos, 3) in (input, position) order, matching mlp_coeffs
        def solve2(tests, margin=0.1):
            rows, cols, vals, b = [], [], [], []
            r = 0; base = 4 + 3 * nT                       # vars: s_a, dc(3), T(nT x 3), slacks
            for t in tests:
                La, _, L0, y = data[t]; co = mlp_coeffs(t)
                for i in range(len(y)):
                    for j in range(3):
                        if j == y[i]:
                            continue
                        ent = [(0, -(La[i, y[i]] - La[i, j])), (1 + y[i], -1.0), (1 + j, 1.0), (base + r, -1.0)]
                        for u, w in co[i].items():
                            ent += [(4 + 3 * u + y[i], -w), (4 + 3 * u + j, w)]
                        for cc, v in ent:
                            rows.append(r); cols.append(cc); vals.append(v)
                        b.append((L0[i, y[i]] - L0[i, j]) - margin); r += 1
            A = coo_matrix((vals, (rows, cols)), shape=(r, base + r))
            cost = np.r_[np.zeros(base), np.ones(r)]
            bounds = [(0, None)] + [(None, None)] * (3 + 3 * nT) + [(0, None)] * r
            sol = linprog(cost, A_ub=A, b_ub=np.array(b), bounds=bounds, method="highs")
            if sol.x is None:
                print("LP2 status", sol.status, sol.message, "rows", r, flush=True)
            return sol.x[:base]

        def agree2(x, t):
            La, _, L0, y = data[t]; co = mlp_coeffs(t); Tb = x[4:].reshape(nT, 3)
            M = np.stack([sum((w * Tb[u] for u, w in c_.items()), np.zeros(3)) for c_ in co])
            lg = x[0] * La + M + L0 + x[1:4][None]
            return round(float((lg.argmax(-1) == y).mean()), 4)

        x = solve2(realis)
        out2 = dict(cells=nU, s_a=round(float(x[0]), 4), agreement={t: agree2(x, t) for t in realis})
        print("MLP0 free table, fit on all realisable tests:", json.dumps(out2), flush=True)
        # ceiling: under "delete line MLP0" the program's answer can depend on the input only through (a1 cell, position).
        # Best possible agreement = majority network answer within each (a1 cell, position) group.
        y = data["delete_line " + tm][3].reshape(B, n_pos)
        grp = defaultdict(list)
        for i in range(B):
            for p in range(n_pos):
                grp[(int(c_clean[i, p]), p)].append(int(y[i, p]))
        best = sum(max(np.bincount(v)) for v in grp.values()) / (B * n_pos)
        out2["ceiling_delete_line_mlp0_given_a1_pos"] = round(float(best), 4)
        # what else would determine it? add the current token / the token one step back
        for extra in ("token", "prev token"):
            g2 = defaultdict(list)
            for i in range(B):
                for p in range(n_pos):
                    e = int(tk[i, p]) if extra == "token" else (int(tk[i, p - 1]) if p > 0 else -1)
                    g2[(int(c_clean[i, p]), p, e)].append(int(y[i, p]))
            out2[f"ceiling_given_a1_pos_{extra.replace(' ', '_')}"] = round(float(sum(max(np.bincount(v)) for v in g2.values()) / (B * n_pos)), 4)
        print("ceilings:", json.dumps({k: v for k, v in out2.items() if k.startswith("ceiling")}), flush=True)
        json.dump(out2, open(OUTD / "interv_fit_lp2.json", "w"), indent=1)
        sys.exit(0)
    allt = list(data)
    traint = [" ".join(map(str, i)) for i in interventions(train=True)]
    out = {}
    for nm, tests in (("identity (s=1, dc=0)", None), ("fit on train tests", traint), ("fit on ALL tests", allt),
                      ("fit on all but values", [t for t in allt if not t.startswith("value")])):
        x = np.array([1.0, 1.0, 0, 0, 0]) if tests is None else solve(tests)
        out[nm] = dict(params=[round(float(v), 4) for v in x], agreement={t: agree(x, t) for t in allt})
        print(nm, json.dumps(out[nm]), flush=True)
    json.dump(out, open(OUTD / "interv_fit_lp.json", "w"), indent=1)
    sys.exit(0)
before = evaluate()
print("before:", json.dumps(before), flush=True)
params = [oa.output_vertex_oa, oa.q_bias_term] + ([log_scale[k] for k in outputs] if USE_SCALES else [])
FIT_MLP = os.environ.get("FIT_MLP") == "1"
LOSS = os.environ.get("LOSS", "ce")
mlp_params = []
if FIT_MLP:
    mlp_mod = oa.MLPs if hasattr(oa, "MLPs") else hk.model.transformer.h[0].mlp
    mlp_params = list(mlp_mod.parameters())
    mlp_init = [p_.detach().clone() for p_ in mlp_params]
    print("MLP0 refit:", type(mlp_mod).__name__, sum(p_.numel() for p_ in mlp_params), "params", flush=True)
FIT_ATTN = os.environ.get("FIT_ATTN") == "1"
attn_params, attn_init = [], []
if FIT_ATTN:
    for l_ in sorted({l for l, _ in heads}):
        at = hk.model.transformer.h[l_].attn; sp, hd = at.split_size, at.head_dim
        msk = torch.zeros_like(at.c_attn.weight)
        for (ll, h_) in heads:
            if ll == l_:
                msk[:, h_ * hd:(h_ + 1) * hd] = 1; msk[:, sp + h_ * hd: sp + (h_ + 1) * hd] = 1   # Q and K of program heads only
        at.c_attn.weight.requires_grad_(True)
        at.c_attn.weight.register_hook(lambda g, m_=msk: g * m_)
        attn_params.append(at.c_attn.weight); attn_init.append((at.c_attn.weight.detach().clone(), msk))
if FIT_INTER:
    params += list(inter_scale.values())


def score_tables():
    """program's token x token attention-score table per program head (q from wte, k from wte), before softmax scaling"""
    out = {}
    with torch.no_grad():
        for (l_, h_) in heads:
            at = hk.model.transformer.h[l_].attn; sp, hd = at.split_size, at.head_dim
            E = hk.model.transformer.wte.weight
            out[(l_, h_)] = (E @ at.c_attn.weight[:, h_ * hd:(h_ + 1) * hd]) @ (E @ at.c_attn.weight[:, sp + h_ * hd: sp + (h_ + 1) * hd]).T
    return out


scores_init = score_tables()
for p_ in params + mlp_params + attn_params:
    p_.requires_grad_(True)
opt = torch.optim.Adam([dict(params=params, lr=a.lr)] + ([dict(params=mlp_params, lr=1e-3)] if mlp_params else [])
                       + ([dict(params=attn_params, lr=float(os.environ.get("ATTN_LR", "3e-3")))] if attn_params else []))


def hinge(pl, y, margin=float(os.environ.get("MARGIN", "0.5"))):
    """multiclass margin loss: every wrong class must trail the network's answer by `margin` (no reward for flattening)"""
    pl = pl.reshape(-1, pl.shape[-1]); y = y.reshape(-1)
    d = pl.gather(1, y[:, None]) - pl
    d = d.scatter(1, y[:, None], float("inf"))
    return F.relu(margin - d).sum(1).mean()
g = torch.Generator().manual_seed(0)
train_ivs = interventions(train=True)
LOGIT_ALPHA = torch.zeros((), requires_grad=True); LOGIT_CE_W = float(os.environ.get("LOGIT_CE_W", "0.1"))
if LOSS == "logit":
    with torch.no_grad():
        _nl = net_logits(toks[FIT_IDX[:2000]])[0]; NET_LOGIT_STD = (_nl - _nl.mean(-1, keepdim=True)).std().item()
        _pl = prog_logits(toks[FIT_IDX[:2000]]); LOGIT_ALPHA.fill_(math.log(NET_LOGIT_STD ** -1 * 1.0 / (_pl - _pl.mean(-1, keepdim=True)).std().item() * NET_LOGIT_STD))
    opt.add_param_group(dict(params=[LOGIT_ALPHA], lr=0.01))
    print("logit loss: net centred-logit std", round(NET_LOGIT_STD, 2), flush=True)
with torch.enable_grad():
    for step in range(a.steps):
        idx = FIT_IDX[torch.randint(0, len(FIT_IDX), (a.batch,), generator=g)]; tk = toks[idx]
        perm = torch.randperm(a.batch, generator=g)
        loss = 0.0
        for iv in train_ivs:
            pl, nl = run_iv(tk, iv, perm)
            # cross-entropy against the network's answers, each test weighted equally
            if LOSS == "hinge":
                loss = loss + hinge(pl, nl.argmax(-1)) / len(train_ivs)
            elif LOSS == "logit":   # match the network's logit SHAPE (margins): centred logits, one learned global scale
                pc = pl - pl.mean(-1, keepdim=True); nc = (nl - nl.mean(-1, keepdim=True)) / NET_LOGIT_STD
                loss = loss + ((pc * LOGIT_ALPHA.exp() - nc) ** 2).mean() / len(train_ivs) \
                    + LOGIT_CE_W * F.cross_entropy(pl.reshape(-1, pl.shape[-1]), nl.argmax(-1).reshape(-1)) / len(train_ivs)
            else:  # cross-entropy against the network's answers, each test weighted equally
                loss = loss + F.cross_entropy(pl.reshape(-1, pl.shape[-1]), nl.argmax(-1).reshape(-1)) / len(train_ivs)
        opt.zero_grad(); loss.backward(); opt.step()
        if os.environ.get("S_MAX") and USE_SCALES:          # cap on output-term scales, as in the LP fit
            with torch.no_grad():
                for v_ in log_scale.values():
                    v_.clamp_(max=math.log(float(os.environ["S_MAX"])))
        if step % 50 == 0:
            print("step", step, "loss", round(loss.item(), 4), "scales", {k: round(v.exp().item(), 3) for k, v in log_scale.items()}, flush=True)
for p_ in params + mlp_params + attn_params:
    p_.requires_grad_(False)
scores_after = score_tables()
used_ids = sorted(set(meta["tl_in_to_id"].values())) if isinstance(meta.get("tl_in_to_id"), dict) else list(meta["tl_in_to_id"])
attn_drift = {f"L{l}H{h}": round(float((scores_after[(l, h)][used_ids][:, used_ids] - scores_init[(l, h)][used_ids][:, used_ids]).norm()
                                      / scores_init[(l, h)][used_ids][:, used_ids].norm()), 4) for (l, h) in heads} if FIT_ATTN else None
score_tables_out = {f"L{l}H{h}": dict(before=scores_init[(l, h)][used_ids][:, used_ids].round(decimals=2).tolist(),
                                      after=scores_after[(l, h)][used_ids][:, used_ids].round(decimals=2).tolist()) for (l, h) in heads} if FIT_ATTN else None
mlp_drift = round(float(sum((p_ - q_).norm() ** 2 for p_, q_ in zip(mlp_params, mlp_init)) ** 0.5 /
                        sum(q_.norm() ** 2 for q_ in mlp_init) ** 0.5), 4) if mlp_params else None
after = evaluate()
print("after:", json.dumps(after), flush=True)
TAG = os.environ.get("TAG", "")
res = dict(model=name, steps=a.steps, loss=LOSS, fit_mlp=FIT_MLP, mlp_relative_drift=mlp_drift, fit_attn=FIT_ATTN,
           attn_score_relative_drift=attn_drift, score_tables=score_tables_out, fit_inter=FIT_INTER,
           inter_weights={f"{l}<-{src}": round(float(w.exp()), 4) for (l, src), w in inter_scale.items()} if FIT_INTER else None, scales={k: round(v.exp().item(), 4) for k, v in log_scale.items()} if USE_SCALES else None, train_interventions=[" ".join(map(str, i)) for i in train_ivs],
           before=before, after=after, seconds=round(time.perf_counter() - t0, 1))
outd = OUTD
json.dump(res, open(outd / f"interv_fit{TAG}.json", "w"), indent=1)
torch.save(oa, outd / f"oa_vecs_interv_fit{TAG}.pt")
print(json.dumps({k: v for k, v in res.items() if k not in ("before", "after")}), flush=True)
