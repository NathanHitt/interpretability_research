"""Restricted network: the exact network, but every consumer (head q / k / v input, MLP input, unembedding) sees ONLY the
paths of a program structure (stage-2 config), plus the clean mean of everything else. A fast surrogate for "a program
with this structure" (no refitting), used by the v1 repair loop (S3) to score candidate paths. No-LayerNorm models.

Interventions mirror the network-side definitions used in certification:
  ("swap_head", l, h, perm)   every path through head (l,h) takes its donor value (donor = inputs reordered by perm)
  ("delete_line", var)         the line's path takes its clean mean (per position)
  ("delete_output", path)      the path's contribution to the final residual is removed
  ("value", var, c)            an aggregate over wte / wpe takes the value vector of category c at all positions
"""
from __future__ import annotations

import math

import torch

from .path_relevance import PAT, PathRelevance


class Restricted:
    def __init__(self, R: PathRelevance, cfg, global_means=False):
        """global_means=True: stand-ins are means over inputs AND positions (what the decompiler's OA vectors are);
        False: per-position clean means (the original surrogate)."""
        self.R, self.cfg, self.global_means = R, cfg, global_means
        self._red = (0, 1) if global_means else (0,)
        self.sd, self.L, self.H = R.sd, R.L, R.H
        self.means = self._means()

    # ---- consumer inputs of the config
    def consumers(self):
        cs = []
        for l in range(self.L):
            for side in "qkv":
                for h in range(self.H):
                    if self.cfg[l][side][h]:
                        cs.append((("head", l, h, side), self.cfg[l][side][h]))
            if self.cfg[l]["mlp"]:
                cs.append((("mlp", l), self.cfg[l]["mlp"]))
        cs.append((("lm_head",), self.cfg["lm_head"]))
        return cs

    def _full_input(self, con, idx):
        R = self.R
        if con[0] == "lm_head":
            return R.final[idx]
        if con[0] == "mlp":
            return R.mid[con[1]][idx]
        return R.pre[con[1]][idx]

    def _means(self):
        """clean mean (per position) of each consumer's input minus its config paths (full network)"""
        R, out = self.R, {}
        idx = torch.arange(R.N)
        for con, paths in self.consumers():
            full = self._full_input(con, idx)
            part = sum((R.comp(p, idx) for p in paths), torch.zeros_like(full))
            out[con] = (full - part).mean(self._red, keepdim=True)
        # heads without a config side still need a value for q / k (uniform attention is fine): use full clean mean
        return out

    # ---- restricted forward
    def _comp(self, path, cache, iv):
        """component of `path` in the restricted run (cache), honouring interventions"""
        nodes = PAT.findall(path)
        # intervention: delete_line / value on exactly this path
        if iv and iv[0] == "delete_line" and iv[1] == path:
            return cache["line_mean"][path]
        if iv and iv[0] == "value" and iv[1] == path:
            vv = cache["value_vec"]
            if isinstance(vv, tuple):       # (u(BOS), u(c)): keep the head's attention on position 0
                _, l0, h0 = nodes[0].split("-"); w = cache["A"][int(l0)][:, int(h0), :, 0:1]
                return w * vv[0] + (1 - w) * vv[1]
            return vv.expand(cache["toks"].shape[0], cache["toks"].shape[1], -1)
        first = nodes[0]
        if iv and iv[0] == "swap_head" and first == f"attn_output-{iv[1]}-{iv[2]}":
            return self._comp(path, cache["donor"], None)
        last = nodes[-1]
        T = cache["toks"].shape[1]
        if len(nodes) == 1:
            if last == "wte":
                return self.sd["embed.W_E"][cache["toks"]]
            if last == "wpe":
                return self.sd["pos_embed.W_pos"][:T].expand(cache["toks"].shape[0], -1, -1)
            return cache["mlp"][int(last[4:])]
        _, l_, h_ = first.split("-"); l_, h_ = int(l_), int(h_)
        rest = "-".join(nodes[1:])
        p = f"blocks.{l_}."
        return cache["A"][l_][:, h_] @ (self._comp(rest, cache, iv) @ self.sd[p + "attn.W_V"][h_]) @ self.sd[p + "attn.W_O"][h_]

    def forward(self, toks, iv=None, donor_cache=None, line_mean=None, value_vec=None):
        sd, T = self.sd, toks.shape[1]
        cache = dict(toks=toks, A={}, mlp={}, donor=donor_cache, line_mean=line_mean or {}, value_vec=value_vec)
        for l in range(self.L):
            A_l = torch.zeros(toks.shape[0], self.H, T, T)
            for h in range(self.H):
                q_p, k_p = self.cfg[l]["q"][h], self.cfg[l]["k"][h]
                if not (q_p or k_p or self.cfg[l]["v"][h]):
                    continue
                qin = sum((self._comp(p_, cache, iv) for p_ in q_p), torch.zeros(1)) + self.means.get(("head", l, h, "q"), self.R.pre[l].mean(self._red, keepdim=True))
                kin = sum((self._comp(p_, cache, iv) for p_ in k_p), torch.zeros(1)) + self.means.get(("head", l, h, "k"), self.R.pre[l].mean(self._red, keepdim=True))
                pf = f"blocks.{l}."
                q = qin @ sd[pf + "attn.W_Q"][h] + sd[pf + "attn.b_Q"][h]
                k = kin @ sd[pf + "attn.W_K"][h] + sd[pf + "attn.b_K"][h]
                s = q @ k.transpose(-1, -2) / math.sqrt(self.R.cfg["d_head"])
                if self.R.M.causal:
                    s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
                A_l[:, h] = s.softmax(-1)
            cache["A"][l] = A_l
            if self.cfg[l]["mlp"]:
                m_in = sum((self._comp(p_, cache, iv) for p_ in self.cfg[l]["mlp"]), torch.zeros(1)) + self.means[("mlp", l)]
                cache["mlp"][l] = self.R._mlp(l, m_in)
            else:
                cache["mlp"][l] = self.R.mlp[l].mean(self._red, keepdim=True).expand(toks.shape[0], T, -1)
        fin = self.means[("lm_head",)].expand(toks.shape[0], T, -1).clone()
        for p_ in self.cfg["lm_head"]:
            if iv and iv[0] == "delete_output" and iv[1] == p_:
                continue
            fin = fin + self._comp(p_, cache, iv)
        return self.R.M.logits(fin)[:, 1:].argmax(-1), cache

    def line_mean(self, var):
        """clean mean (per position) of a line's path in the restricted model"""
        _, cache = self.forward(self.R.toks)
        return {var: self._comp(var, cache, None).mean(0, keepdim=True)}
