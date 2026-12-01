"""V1-IIT: intervention-aware fitting of a v1 program's free parameters (stand-in constants, query biases).
Loss = KL(program || network) on answer positions under: clean, swap of each program head, deletion (average value)
of each line. Held out: deletion of each output term; value interventions on aggregates over wte (all categories).
usage: python scripts/v1_interv_fit.py <model> [--steps 300] [--lr 0.01]   (program = runs/V1/<model>/fit)"""
import argparse, copy, importlib.util, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--lr", type=float, default=0.01); ap.add_argument("--batch", type=int, default=256)
a = ap.parse_args()
os.environ["PROGRAM_DIR"] = str(ROOT / "runs" / "V1" / a.model / "fit")
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb)
i5 = lb.i5
from ibdecomp.path_relevance import PAT  # noqa: E402
torch.set_num_threads(4)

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


def prog_logits(tk, patch_heads=None, patch_pre=None):
    ids, pos = P.layout(tk)
    P.patch = patch_heads; pre["patch"] = patch_pre or {}
    lg = hk(masks=torch.ones((1, 1)), oa_vecs=oa, input_ids=ids, position_ids=pos).logits
    P.patch = None; pre["patch"] = {}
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
            q = x @ sd[p + "attn.W_Q"][h] + sd[p + "attn.b_Q"][h]; k = x @ sd[p + "attn.W_K"][h] + sd[p + "attn.b_K"][h]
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
            new = mean_line if iv[0] == "delete_line" else value_vec.expand_as(cur)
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


TRAIN_OUTPUTS = os.environ.get("TRAIN_OUTPUTS") == "1"     # variant B: output-term deletions also trained on


def interventions(train=True):
    ivs = [("clean",)] + [("swap", l, h) for (l, h) in heads] + [("delete_line", v) for v in lines]
    if not train or TRAIN_OUTPUTS:
        ivs += [("delete_output", p) for p in outputs]
    if not train:
        for v in lines:
            if v.startswith("attn") and v.count("attn_output") == 1 and v.endswith("-wte"):
                ivs += [("value", v, cc) for cc in range(len(c.token_map))]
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
    if kind == "delete_line":
        v = iv[1]
        rec = prog_record(tk)
        pm = rec[v].mean(0, keepdim=True)
        if v.startswith("attn"):
            l, h = int(v.split("-")[1]), int(v.split("-")[2])
            pl = prog_logits(tk, patch_heads=[(l, h, {v: pm})])
        else:
            pl = prog_logits(tk, patch_pre={v: pm})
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
        conv_id = meta["tl_in_to_id"][cc]
        blk = hk.model.transformer.h[l]; at = blk.attn
        x_ = hk.model.transformer.wte.weight[conv_id].view(1, 1, -1)
        LN = hk.oa_vecs.LN_var[hk.oa_vecs.to_LN_idx[(l, "v", h, "wte")]].exp()
        xn = hk.linear_layer_norm(hk.ln_1[l], x_, LN, bias=False)
        sp, hd = at.split_size, at.head_dim
        pvec = (xn @ at.c_attn.weight[:, 2 * sp + h * hd: 2 * sp + (h + 1) * hd]) @ at.c_proj.weight[h * hd:(h + 1) * hd]
        nvec = (sd["embed.W_E"][cc] @ sd[f"blocks.{l}.attn.W_V"][h] @ sd[f"blocks.{l}.attn.W_O"][h]).view(1, 1, -1)
        return prog_logits(tk, patch_heads=[(l, h, {v: pvec.detach()})]), net_logits(tk, iv=("value", v), value_vec=nvec)[0]


@torch.no_grad()
def evaluate(n_eval=3000):
    idx = torch.randperm(N, generator=torch.Generator().manual_seed(42))[:n_eval]
    tk = toks[idx]; perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(43))
    out = {}
    for iv in interventions(train=False):
        pl, nl = run_iv(tk, iv, perm)
        out[" ".join(map(str, iv))] = round((pl.argmax(-1) == nl.argmax(-1)).float().mean().item(), 4)
    return out


t0 = time.perf_counter()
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

    def prog_logits(tk, patch_heads=None, patch_pre=None):  # noqa: F811  (decomposing wrapper)
        base = dict(patch_pre or {}); z = torch.zeros(1, 1, hk.model.config.n_embd)
        L = orig_prog(tk, patch_heads, base)
        Lna = orig_prog(tk, patch_heads, {**base, ta: z}); Lnm = orig_prog(tk, patch_heads, {**base, tm: z})
        L0 = orig_prog(tk, patch_heads, {**base, ta: z, tm: z})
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

    allt = list(data)
    traint = [" ".join(map(str, i)) for i in interventions(train=True)]
    out = {}
    for nm, tests in (("identity (s=1, dc=0)", None), ("fit on train tests", traint), ("fit on ALL tests", allt),
                      ("fit on all but values", [t for t in allt if not t.startswith("value")])):
        x = np.array([1.0, 1.0, 0, 0, 0]) if tests is None else solve(tests)
        out[nm] = dict(params=[round(float(v), 4) for v in x], agreement={t: agree(x, t) for t in allt})
        print(nm, json.dumps(out[nm]), flush=True)
    json.dump(out, open(ROOT / "runs" / "V1" / name / "interv_fit_lp.json", "w"), indent=1)
    sys.exit(0)
before = evaluate()
print("before:", json.dumps(before), flush=True)
params = [oa.output_vertex_oa, oa.q_bias_term] + ([log_scale[k] for k in outputs] if USE_SCALES else [])
for p_ in params:
    p_.requires_grad_(True)
opt = torch.optim.Adam(params, lr=a.lr)
g = torch.Generator().manual_seed(0)
train_ivs = interventions(train=True)
with torch.enable_grad():
    for step in range(a.steps):
        idx = torch.randint(0, N, (a.batch,), generator=g); tk = toks[idx]
        perm = torch.randperm(a.batch, generator=g)
        loss = 0.0
        for iv in train_ivs:
            pl, nl = run_iv(tk, iv, perm)
            # cross-entropy against the network's answers, each test weighted equally
            loss = loss + F.cross_entropy(pl.reshape(-1, pl.shape[-1]), nl.argmax(-1).reshape(-1)) / len(train_ivs)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            print("step", step, "loss", round(loss.item(), 4), "scales", {k: round(v.exp().item(), 3) for k, v in log_scale.items()}, flush=True)
for p_ in params:
    p_.requires_grad_(False)
after = evaluate()
print("after:", json.dumps(after), flush=True)
TAG = os.environ.get("TAG", "")
res = dict(model=name, steps=a.steps, scales={k: round(v.exp().item(), 4) for k, v in log_scale.items()} if USE_SCALES else None, train_interventions=[" ".join(map(str, i)) for i in train_ivs],
           before=before, after=after, seconds=round(time.perf_counter() - t0, 1))
outd = ROOT / "runs" / "V1" / name
json.dump(res, open(outd / f"interv_fit{TAG}.json", "w"), indent=1)
torch.save(oa, outd / f"oa_vecs_interv_fit{TAG}.pt")
print(json.dumps({k: v for k, v in res.items() if k not in ("before", "after")}), flush=True)
