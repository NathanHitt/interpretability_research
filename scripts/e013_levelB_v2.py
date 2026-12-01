"""E013 / I5 level B v2: intervention consistency of the READABLE D-RASP program (pruned graph + MLP lookup tables +
named attention / logit primitives), run with the decompiler's own primitive execution.

Program variables are computed symbolically along paths (show_heatmap.get_product_for_one_side_multi_source). An
intervention replaces a set of path variables with their values on a donor input:
  test 1 (head):     every variable whose path passes through head h (suffix starting "attn_output-l-h-");
  test 2 (variable): one program variable: an aggregate "attn_output-l-h-<src>" or an MLP variable "mlp-l".
Numeric activations with the same names (used by MLPs that have no lookup table) are patched the same way.
Network counterparts (plain-torch TL forward, no LayerNorm, so path decomposition is exact):
  head h -> h's output := its donor value;  aggregate attn_output-l-h-<src> -> h's output += comp(donor) - comp(base),
  comp = the part of h's output carried by source path <src>;  mlp-l -> MLP l's output := its donor value.
Agreement = share of inputs where program and network give the same answer at every position (2 donor orders).
usage: python scripts/e013_levelB_v2.py <model> [...]
"""
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec)
_argv = sys.argv[1:]
sys.argv = sys.argv[:1]
spec.loader.exec_module(lb)
i5, ad = lb.i5, lb.ad
import show_heatmap  # noqa: E402  (decompiler module; cwd/sys.path set by the adapter)
from attention_primitives_hook import primitives_attention_forward  # noqa: E402
from logits_primitives_hook import lm_head_hook  # noqa: E402
from run_pretty_example import get_primitives_in_classes  # noqa: E402

torch.set_grad_enabled(False)
N_DONORS, CHUNK = 2, 1024
PAT = r'attn_output-\d+-\d+|mlp-\d+|lm_head|wte|wpe'


# ---------------------------------------------------------------- program side
class State:
    mode = None          # None | "record" | "patch"
    match = None         # suffix -> bool
    sym = {}             # suffix -> donor dep tensor
    num = {}             # activation name -> donor numeric tensor


S = State()
_orig_gp = show_heatmap.get_product_for_one_side_multi_source


def _gp(hm, oa, cm, path, ids, pos):
    r = _gp_inner(hm, oa, cm, path, ids, pos)
    if getattr(S, "capture", None) is not None and path == S.capture:
        S.captured = r[0]
    return r


def _gp_inner(hm, oa, cm, path, ids, pos):
    if S.mode is None:
        return _orig_gp(hm, oa, cm, path, ids, pos)
    if path.startswith("mlp"):
        if S.match(path):
            if S.mode == "record":
                r = _orig_gp(hm, oa, cm, path, ids, pos)
                S.sym[path] = r[0]
                return r
            return S.sym[path], _orig_gp(hm, oa, cm, path, ids, pos)[1]
        return _orig_gp(hm, oa, cm, path, ids, pos)
    nodes = re.findall(PAT, path)
    for i in range(len(nodes)):
        suf = "-".join(nodes[i:])
        if S.match(suf):
            if S.mode == "record":
                S.sym[suf] = _orig_gp(hm, oa, cm, suf, ids, pos)[0]
                return _orig_gp(hm, oa, cm, path, ids, pos)
            dep = None
            for nd in nodes[:i]:
                assert nd.startswith("attn_output"), path
                _, l_, h_ = nd.split("-")
                A = show_heatmap.get_attn_weights_for_head(hm, int(l_), int(h_)).squeeze(0)
                dep = A if dep is None else dep @ A
            d = S.sym[suf]
            dep = d if dep is None else dep @ d
            return dep, _orig_gp(hm, oa, cm, path, ids, pos)[1]
    return _orig_gp(hm, oa, cm, path, ids, pos)


show_heatmap.get_product_for_one_side_multi_source = _gp


class PrimProgram:
    def __init__(self, name):
        hooked, oa, meta, src = lb.load_program(name)
        exp = ROOT / "runs" / src
        self.hk, self.oa, self.meta, self.src = hooked, oa, meta, src
        cfgs = sorted((exp / "attention_primitives" / "configs").glob("*.json"))
        assert cfgs, f"no primitives for {src}"
        Pj = json.load(open(cfgs[0]))
        self.reported_acc_match = Pj.get("acc_match")
        self.prims = get_primitives_in_classes(Pj["primitives"])
        cp = exp / "converted_mlp.pt"
        self.conv = torch.load(cp, map_location="cpu", weights_only=False) if cp.exists() else {}
        tok = ad.patching_data.customTokenizer(meta["vocab_names"])
        hk = hooked
        hk.save_matrices, hk.saved_matrices, hk.model_name, hk.save_matrices_path = False, set(), name, "/dev/null"
        hk.model.transformer.wte.register_forward_hook(lambda m, i, o: setattr(hk, "wte_inputs", i[0].detach()))
        hk.model.transformer.wpe.register_forward_hook(lambda m, i, o: setattr(hk, "wpe_inputs", i[0].detach()))

        def af(module, layer=None):
            self._patch_numeric()
            primitives_attention_forward(hk, module, layer, primitives=self.prims, tokenizer=tok, converted_mlp=self.conv, oa_vecs=oa)
            self._record_or_patch_numeric()
            return None

        hk.attention_forward = af
        old = [h for h in hk.hooks if h.id in h.__getstate__()[0] and h.__getstate__()[0][h.id] == hk.lm_head_hook]
        assert len(old) == 1
        old[0].remove()

        def lmh(module, inp, out):
            self._patch_numeric()
            self._record_or_patch_numeric()
            return lm_head_hook(module, inp, out, hooked_model=hk, primitives=self.prims, tokenizer=tok,
                                converted_mlp=self.conv, oa_vecs=oa)

        hk.model.lm_head.register_forward_hook(lmh)
        self.out_ids = torch.tensor(meta["out_idx_to_id"])
        self.config = hk.config

    def _patch_numeric(self):
        if S.mode == "patch":
            for k in list(self.hk.activations):
                if k in S.num and S.match(k):
                    self.hk.activations[k] = S.num[k]

    def _record_or_patch_numeric(self):
        if S.mode == "record":
            for k, v in self.hk.activations.items():
                if (k.startswith("attn_output") or k.startswith("mlp")) and S.match(k):
                    S.num[k] = v.clone()
        else:
            self._patch_numeric()

    def answers(self, tl_toks):
        tl2id = torch.tensor(self.meta["tl_in_to_id"])
        B, T = tl_toks.shape
        ids = torch.cat([tl2id[tl_toks], torch.full((B, 1), self.meta["specials"]["eos"])], 1)
        pos = torch.cat([torch.arange(T), torch.tensor([self.meta["n_ctx"]])]).repeat(B, 1)
        self.hk.input_ids, self.hk.position_ids = ids, pos
        lg = self.hk(masks=torch.ones((1, 1)), oa_vecs=self.oa, input_ids=ids, position_ids=pos).logits
        return lg[:, 1:T][:, :, self.out_ids].argmax(-1)

    def run(self, toks, match=None, donor_toks=None):
        """answers on toks; if match is given, variables matching it take their values on donor_toks"""
        if match is None:
            S.mode = None
            return self.answers(toks)
        S.match, S.sym, S.num = match, {}, {}
        S.mode = "record"
        self.answers(donor_toks)
        S.mode = "patch"
        out = self.answers(toks)
        S.mode = None
        return out

    def variables(self):
        vs = []
        for l in range(len(self.hk.model.transformer.h)):
            for h, srcs in self.config[l]["v"].items():
                vs += [f"attn_output-{l}-{h}-{s}" for s in srcs]
            if self.config[l]["mlp"]:
                vs.append(f"mlp-{l}")
        return vs


# ---------------------------------------------------------------- network side
class Net:
    def __init__(self, sd, cfg):
        self.sd, self.cfg = sd, cfg
        self.L, self.H = cfg["n_layers"], cfg["n_heads"]
        self.M = lb.TLForward(sd, cfg)

    def attn(self, l, x):
        sd, p, T = self.sd, f"blocks.{l}.", x.shape[1]
        q = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_Q"]) + sd[p + "attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_K"]) + sd[p + "attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_V"]) + sd[p + "attn.b_V"]
        s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(self.cfg["d_head"])
        if self.M.causal:
            s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        A = s.softmax(-1)
        return A, torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", A, v), sd[p + "attn.W_O"])

    def mlp(self, l, xm):
        sd, p = self.sd, f"blocks.{l}."
        return self.M.act(xm @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]

    def forward(self, toks, iv=None, donor=None):
        """iv: None | ("head", l, h) | ("agg", l, h, src) | ("mlp", l); donor = cache of the donor input.
        Returns (answers, cache)."""
        x = self.M.embed(toks)
        cache = dict(toks=toks, A={}, ho={}, mlp={})
        for l in range(self.L):
            A, ho = self.attn(l, x)
            cache["A"][l], cache["ho"][l] = A, ho.clone()
            if iv is not None and iv[1] == l:
                if iv[0] == "head":
                    ho[:, :, iv[2]] = donor["ho"][l][:, :, iv[2]]
                elif iv[0] == "agg":
                    path = f"attn_output-{l}-{iv[2]}-{iv[3]}"
                    ho[:, :, iv[2]] += self.comp(path, donor) - self.comp(path, cache)
            xm = x + ho.sum(2) + self.sd[f"blocks.{l}.attn.b_O"]
            m = self.mlp(l, xm)
            cache["mlp"][l] = m.clone()
            if iv is not None and iv[0] == "mlp" and iv[1] == l:
                m = donor["mlp"][l]
            x = xm + m
        return self.M.logits(x)[:, 1:].argmax(-1), cache

    def comp(self, path, cache):
        nodes = re.findall(PAT, path)
        last = nodes[-1]
        T = cache["toks"].shape[1]
        if last == "wte":
            v = self.sd["embed.W_E"][cache["toks"]]
        elif last == "wpe":
            v = self.sd["pos_embed.W_pos"][:T].expand(cache["toks"].shape[0], -1, -1)
        elif last.startswith("mlp"):
            v = cache["mlp"][int(last.split("-")[1])]
        else:
            raise ValueError(path)
        for nd in reversed(nodes[:-1]):
            _, l_, h_ = nd.split("-")
            l_, h_ = int(l_), int(h_)
            p = f"blocks.{l_}."
            v = cache["A"][l_][:, h_] @ (v @ self.sd[p + "attn.W_V"][h_]) @ self.sd[p + "attn.W_O"][h_]
        return v


def head_match(l, h):
    pre = f"attn_output-{l}-{h}-"
    return lambda s: s.startswith(pre)


def main(name):
    c, sd, cfg, toks = i5.setup(name)
    net = Net(sd, cfg)
    P = PrimProgram(name)
    N = toks.shape[0]
    g = torch.Generator().manual_seed(1)
    perms = [torch.randperm(N, generator=g) for _ in range(N_DONORS)]
    chunks = [torch.arange(i, min(i + CHUNK, N)) for i in range(0, N, CHUNK)]
    net_clean = torch.cat([net.forward(toks[ix])[0] for ix in chunks])
    prog_clean = torch.cat([P.run(toks[ix]) for ix in chunks])
    prog_heads = {(l, int(h)) for l in range(net.L) for t in ("v", "qk", "k") for h, ps in P.config[l][t].items() if ps}
    res = dict(model=name, task=c.description, inputs=N, donors=N_DONORS, program=P.src,
               reported_acc_match=P.reported_acc_match,
               clean_agreement=round((prog_clean == net_clean).all(-1).float().mean().item(), 4),
               program_heads=[f"L{l}H{h}" for l, h in sorted(prog_heads)], heads={}, variables={})

    def evaluate(net_iv, prog_match, in_program):
        ag, nc = [], []
        for p in perms:
            nets, progs = [], []
            for ix in chunks:
                _, dcache = net.forward(toks[p[ix]])
                nets.append(net.forward(toks[ix], net_iv, dcache)[0])
                progs.append(P.run(toks[ix], prog_match, toks[p[ix]]) if in_program else prog_clean[ix])
            nt, pr = torch.cat(nets), torch.cat(progs)
            ag.append((pr == nt).all(-1).float().mean().item())
            nc.append((nt != net_clean).any(-1).float().mean().item())
        return dict(agreement=round(sum(ag) / len(ag), 4), network_change=round(sum(nc) / len(nc), 4), in_program=in_program)

    for l in range(net.L):
        for h in range(net.H):
            res["heads"][f"L{l}H{h}"] = evaluate(("head", l, h), head_match(l, h), (l, h) in prog_heads)
    for v in P.variables():
        if v.startswith("mlp"):
            iv = ("mlp", int(v.split("-")[1]))
        else:
            _, l_, h_, *rest = v.split("-")
            iv = ("agg", int(l_), int(h_), "-".join(rest))
        res["variables"][v] = evaluate(iv, (lambda vv: (lambda s: s == vv))(v), True)
    for key in ("heads", "variables"):
        vals = [r["agreement"] for r in res[key].values()]
        res[f"{key}_mean"], res[f"{key}_worst"] = round(sum(vals) / len(vals), 4), min(vals)
        res[f"{key}_worst_at"] = min(res[key], key=lambda k: res[key][k]["agreement"])
    out = ROOT / "runs" / "E013"
    out.mkdir(parents=True, exist_ok=True)
    tag = os.environ.get("OUT_TAG", "")
    json.dump(res, open(out / f"levelB2_{name}{tag}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("heads", "variables")}), flush=True)
    print(json.dumps(res["variables"]), flush=True)


if __name__ == "__main__":
    for nm in _argv:
        main(nm)
