"""Path-level single-swap relevance for no-LayerNorm InterpBench models (pipeline step 6 at path granularity, E014).

Consumers: the q, k and v inputs of every head, every MLP input, and the unembedding ("lm_head").
A *path* is named as in the decompiler: "wte", "wpe", "mlp-l", or "attn_output-l-h-<path>" = the part of head (l,h)'s
output whose value came along <path>. "attn_output-l-h" (no suffix) = head (l,h)'s whole output.
Swap of (consumer, path): the consumer's input gets comp(path, donor) - comp(path, base) added; nothing else sees it;
everything downstream of the consumer is recomputed (path patching). Without LayerNorm this decomposition is exact.

Search (coarse to fine): level 1 = every (consumer, first-order source) edge; level 2 = every relevant edge whose source
is a head is split into that head's value sources, recursively along relevant splits.
Relevance: a swap is relevant iff it changes the answer (at any position) on more than delta of (input, donor) pairs.
Constant test (const_test=True, D14 amendment 2026-12-01, V1b): ALSO relevant if replacing the path / node by its mean
over inputs AND positions (the decompiler's position-independent stand-in) changes the answer on more than delta of the
inputs. Swaps cannot see position-carried information (donor and base share positions); a constant destroys it.
"""
from __future__ import annotations

import math
import re
import time

import torch

from .relevance import TLForward

PAT = re.compile(r"attn_output-\d+-\d+|mlp-\d+|wte|wpe")


class PathRelevance:
    def __init__(self, sd, cfg, toks, delta=0.01, n_donors=5, chunk=2048, seed=0, const_test=True, const_n=2000,
                 ablate=None):
        """const_n: the constant test runs on a fixed sample of at most const_n inputs, with early exit (V1b speedup).
        ablate: {("head", l, h) | ("mlp", l): constant} held fixed in every forward (context ablation: relevance of a
        backup member with the other members knocked out)."""
        self.const_test, self._gmean = const_test, {}
        self.M = M = TLForward(sd, cfg)
        self.ablate = dict(ablate or {})
        M.ablate = self.ablate
        self.const_idx = torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(seed + 1))[:const_n]
        self.sd, self.cfg, self.toks = sd, cfg, toks
        self.L, self.H, self.N, self.T = M.L, M.H, toks.shape[0], toks.shape[1]
        self.delta, self.chunk = delta, chunk
        g = torch.Generator().manual_seed(seed)
        self.perms = [torch.randperm(self.N, generator=g) for _ in range(n_donors)]
        self.total = self.N * n_donors
        self.n_checks, self.t0 = 0, time.perf_counter()
        with torch.no_grad():
            self._cache()

    # ------------------------------------------------------------------ forward pieces
    def _head(self, l, h, xq, xk, xv):
        sd, p, T = self.sd, f"blocks.{l}.", xq.shape[1]
        q = xq @ sd[p + "attn.W_Q"][h] + sd[p + "attn.b_Q"][h]
        k = xk @ sd[p + "attn.W_K"][h] + sd[p + "attn.b_K"][h]
        v = xv @ sd[p + "attn.W_V"][h] + sd[p + "attn.b_V"][h]
        s = q @ k.transpose(-1, -2) / math.sqrt(self.cfg["d_head"])
        if self.M.causal:
            s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        A = s.softmax(-1)
        if ("head", l, h) in self.ablate:
            return A, self.ablate[("head", l, h)].view(1, 1, -1).expand(xq.shape[0], T, -1)
        return A, (A @ v) @ sd[p + "attn.W_O"][h]

    def _mlp(self, l, xm):
        sd, p = self.sd, f"blocks.{l}."
        if ("mlp", l) in self.ablate:
            return self.ablate[("mlp", l)].view(1, 1, -1).expand(xm.shape[0], xm.shape[1], -1)
        return self.M.act(xm @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]

    def _cache(self):
        N, T = self.N, self.T
        self.pre, self.mid, self.A, self.ho, self.mlp = [], [], [], [], []
        x = self.M.embed(self.toks)
        for l in range(self.L):
            self.pre.append(x)
            As, hs = [], []
            for h in range(self.H):
                A, o = self._head(l, h, x, x, x)
                As.append(A); hs.append(o)
            self.A.append(torch.stack(As, 1)); self.ho.append(torch.stack(hs, 2))
            xm = x + self.ho[l].sum(2) + self.sd[f"blocks.{l}.attn.b_O"]
            self.mid.append(xm)
            m = self._mlp(l, xm)
            self.mlp.append(m)
            x = xm + m
        self.final = x
        self.base = self.M.logits(x)[:, 1:].argmax(-1)

    # ------------------------------------------------------------------ paths
    def comp(self, path, idx):
        """Component carried by `path` for inputs idx (exact; whole-head leaf = head output incl. value bias)."""
        nodes = PAT.findall(path)
        last = nodes[-1]
        if last == "wte":
            v = self.sd["embed.W_E"][self.toks[idx]]
        elif last == "wpe":
            v = self.sd["pos_embed.W_pos"][: self.T].expand(len(idx), -1, -1)
        elif last.startswith("mlp"):
            v = self.mlp[int(last[4:])][idx]
        else:
            _, l_, h_ = last.split("-")
            v = self.ho[int(l_)][idx][:, :, int(h_)]
        for nd in reversed(nodes[:-1]):
            _, l_, h_ = nd.split("-")
            l_, h_ = int(l_), int(h_)
            p = f"blocks.{l_}."
            v = self.A[l_][idx][:, h_] @ (v @ self.sd[p + "attn.W_V"][h_]) @ self.sd[p + "attn.W_O"][h_]
        return v

    def first_order_sources(self, consumer):
        kind = consumer[0]
        if kind == "head":
            lmax, incl_same_layer_heads = consumer[1], False
        elif kind == "mlp":
            lmax, incl_same_layer_heads = consumer[1], True
        else:
            lmax, incl_same_layer_heads = self.L, False
        src = ["wte", "wpe"]
        for l in range(lmax + (1 if incl_same_layer_heads else 0)):
            src += [f"attn_output-{l}-{h}" for h in range(self.H)]
            if l < lmax:
                src.append(f"mlp-{l}")
        return src

    def children(self, path):
        """Split a path ending in a whole head into that head's value sources."""
        last = PAT.findall(path)[-1]
        if not last.startswith("attn_output"):
            return []
        l = int(last.split("-")[1])
        return [f"{path}-{s}" for s in self.first_order_sources(("head", l, None))]

    # ------------------------------------------------------------------ swaps
    def _run(self, consumer, delta_in, idx):
        kind = consumer[0]
        if kind == "lm_head":
            return self.M.logits(self.final[idx] + delta_in)[:, 1:].argmax(-1)
        if kind == "mlp":
            l = consumer[1]
            x = self.mid[l][idx] + self._mlp(l, self.mid[l][idx] + delta_in)
        else:
            _, l, h, side = consumer
            x0 = self.pre[l][idx]
            xs = {s: x0 + (delta_in if s == side else 0) for s in "qkv"}
            ho = self.ho[l][idx].clone()
            ho[:, :, h] = self._head(l, h, xs["q"], xs["k"], xs["v"])[1]
            x = self.M.finish_layer(l, x0, ho)
        return self.M.run_from(l + 1, x)[:, 1:].argmax(-1)

    @torch.no_grad()
    def preds(self, consumer, paths, perm, idx):
        """Answers for inputs idx when the given path(s) into consumer take their values on donors perm[idx]."""
        paths = [paths] if isinstance(paths, str) else paths
        d = sum(self.comp(p, perm[idx]) - self.comp(p, idx) for p in paths)
        return self._run(consumer, d, idx)

    def gmean(self, path):
        """mean of a path's value over inputs AND positions (the decompiler's constant stand-in)"""
        if path not in self._gmean:
            acc = 0
            for i in range(0, self.N, self.chunk):
                idx = torch.arange(i, min(i + self.chunk, self.N))
                acc = acc + self.comp(path, idx).sum((0, 1))
            self._gmean[path] = (acc / (self.N * self.T)).view(1, 1, -1)
        return self._gmean[path]

    def _const_frac(self, fn):
        """fraction of the const_n sample whose answer changes under fn(idx) -> answers; early exit once relevant"""
        flips, n = 0, len(self.const_idx)
        for i in range(0, n, self.chunk):
            idx = self.const_idx[i:i + self.chunk]
            flips += (fn(idx) != self.base[idx]).any(-1).sum().item()
            if flips > self.delta * n:
                return flips / n
        return flips / n

    @torch.no_grad()
    def check(self, consumer, paths, early_exit=True):
        """Relevance of swapping (or, with const_test, constant-replacing) the given path(s) (jointly) into consumer.
        Returns (relevant, change_frac, exact)."""
        paths = [paths] if isinstance(paths, str) else paths
        if self.const_test:
            cf = self._const_frac(lambda idx: self._run(consumer, sum(self.gmean(p) - self.comp(p, idx) for p in paths), idx))
            if cf > self.delta:
                self.n_checks += 1
                return True, cf, True
        self.n_checks += 1
        flips, decided = 0, False
        for perm in self.perms:
            for i in range(0, self.N, self.chunk):
                idx = torch.arange(i, min(i + self.chunk, self.N))
                flips += (self.preds(consumer, paths, perm, idx) != self.base[idx]).any(-1).sum().item()
                if early_exit and flips > self.delta * self.total:
                    decided = True
                    break
            if decided:
                break
        return flips > self.delta * self.total, flips / self.total, not decided

    # ------------------------------------------------------------------ node relevance (whole-output swaps)
    @torch.no_grad()
    def check_node(self, node, early_exit=True):
        """node = ("head", l, h) or ("mlp", l): replace its whole output by its donor value (a real output); with const_test
        also by its mean over inputs and positions."""
        if self.const_test:
            def fn(idx):
                if node[0] == "head":
                    _, l, h = node
                    ho = self.ho[l][idx].clone()
                    ho[:, :, h] = self.ho[l][:, :, h].mean((0, 1), keepdim=True)
                    return self.M.run_from(l + 1, self.M.finish_layer(l, self.pre[l][idx], ho))[:, 1:].argmax(-1)
                l = node[1]
                return self.M.run_from(l + 1, self.mid[l][idx] + self.mlp[l].mean((0, 1), keepdim=True))[:, 1:].argmax(-1)
            cf = self._const_frac(fn)
            if cf > self.delta:
                return True, cf, True
        flips, decided = 0, False
        for perm in self.perms:
            for i in range(0, self.N, self.chunk):
                idx = torch.arange(i, min(i + self.chunk, self.N))
                if node[0] == "head":
                    _, l, h = node
                    ho = self.ho[l][idx].clone()
                    ho[:, :, h] = self.ho[l][perm[idx]][:, :, h]
                    x = self.M.finish_layer(l, self.pre[l][idx], ho)
                else:
                    l = node[1]
                    x = self.mid[l][idx] + self.mlp[l][perm[idx]]
                flips += (self.M.run_from(l + 1, x)[:, 1:].argmax(-1) != self.base[idx]).any(-1).sum().item()
                if early_exit and flips > self.delta * self.total:
                    decided = True
                    break
            if decided:
                break
        return flips > self.delta * self.total, flips / self.total, not decided

    @torch.no_grad()
    def check_nodes(self, nodes, early_exit=True):
        """Joint whole-output swap of several nodes (names "attn_output-l-h" / "mlp-l"); each takes its donor value."""
        heads = {}
        mlps = set()
        for n in nodes:
            if n.startswith("attn_output"):
                _, l, h = n.split("-"); heads.setdefault(int(l), []).append(int(h))
            else:
                mlps.add(int(n[4:]))
        l0 = min(list(heads) + list(mlps))
        if self.const_test:
            def fn(idx):
                x = self.pre[l0][idx]
                for l in range(l0, self.L):
                    ho = self.M.heads(l, x)
                    for h in heads.get(l, []):
                        ho[:, :, h] = self.ho[l][:, :, h].mean((0, 1), keepdim=True)
                    xm = x + ho.sum(2) + self.sd[f"blocks.{l}.attn.b_O"]
                    x = xm + (self.mlp[l].mean((0, 1), keepdim=True).expand_as(xm) if l in mlps else self._mlp(l, xm))
                return self.M.logits(x)[:, 1:].argmax(-1)
            cf = self._const_frac(fn)
            if cf > self.delta:
                return True, cf, True
        flips, decided = 0, False
        for perm in self.perms:
            for i in range(0, self.N, self.chunk):
                idx = torch.arange(i, min(i + self.chunk, self.N))
                x = self.pre[l0][idx]
                for l in range(l0, self.L):
                    ho = self.M.heads(l, x)
                    for h in heads.get(l, []):
                        ho[:, :, h] = self.ho[l][perm[idx]][:, :, h]
                    xm = x + ho.sum(2) + self.sd[f"blocks.{l}.attn.b_O"]
                    m = self.mlp[l][perm[idx]] if l in mlps else self._mlp(l, xm)
                    x = xm + m
                flips += (self.M.logits(x)[:, 1:].argmax(-1) != self.base[idx]).any(-1).sum().item()
                if early_exit and flips > self.delta * self.total:
                    decided = True
                    break
            if decided:
                break
        return flips > self.delta * self.total, flips / self.total, not decided

    def backup_groups(self, candidates, max_size=3):
        """Among individually irrelevant nodes, find minimal groups whose JOINT swap is relevant (redundant carriers),
        as opposed to inert nodes (joint swap irrelevant). Returns (joint_all, groups)."""
        joint = self.check_nodes(candidates) if candidates else (False, 0.0, True)
        groups = []
        if joint[0]:
            import itertools
            for k in range(2, max_size + 1):
                for g in itertools.combinations(candidates, k):
                    if any(set(prev) <= set(g) for prev in groups):
                        continue
                    if self.check_nodes(list(g))[0]:
                        groups.append(g)
        return joint, groups

    def node_relevance(self):
        out = {}
        for l in range(self.L):
            for h in range(self.H):
                out[f"attn_output-{l}-{h}"] = self.check_node(("head", l, h))
            out[f"mlp-{l}"] = self.check_node(("mlp", l))
        return out

    # ------------------------------------------------------------------ search
    def consumers(self, relevant_nodes=None):
        """All consumers, or (anchored search) only the inputs of relevant nodes plus the unembedding."""
        if relevant_nodes is not None:
            cs = [("head", l, h, s) for l in range(self.L) for h in range(self.H) for s in "qkv"
                  if f"attn_output-{l}-{h}" in relevant_nodes]
            cs += [("mlp", l) for l in range(self.L) if f"mlp-{l}" in relevant_nodes]
            return cs + [("lm_head",)]
        return self._all_consumers()

    def _all_consumers(self):
        cs = [("head", l, h, s) for l in range(self.L) for h in range(self.H) for s in "qkv"]
        cs += [("mlp", l) for l in range(self.L)]
        return cs + [("lm_head",)]

    def run(self, max_depth=4, anchored=True, extra_anchor_nodes=(), anchors=None):
        """anchored: test input paths only for nodes whose whole-output swap is relevant (D14); swapping an input path
        of an inert node can push it into states no real input produces (E014, case 24: L1H2 key <- MLP0 changes 77% of
        answers, L1H2's whole output 0.2%)."""
        res = {}
        if anchors is not None:        # given anchor set: skip the node scan (context runs)
            rel_nodes = set(anchors)
        else:
            self.nodes = self.node_relevance()
            rel_nodes = ({k for k, v in self.nodes.items() if v[0]} | set(extra_anchor_nodes)) if anchored else None
        for c in self.consumers(rel_nodes):
            key = cname(c)
            res[key] = {}
            frontier = []
            for s in self.first_order_sources(c):
                rel, frac, exact = self.check(c, s)
                res[key][s] = dict(relevant=rel, change=round(frac, 5), exact=exact, level=1)
                if rel and s.startswith("attn_output") and (rel_nodes is None or s in rel_nodes):
                    frontier.append(s)  # split only through relevant heads (D14: every node on a path must matter)
            depth = 1
            while frontier and depth < max_depth:
                nxt = []
                for p in frontier:
                    for ch in self.children(p):
                        rel, frac, exact = self.check(c, ch)
                        res[key][ch] = dict(relevant=rel, change=round(frac, 5), exact=exact, level=depth + 1)
                        last = PAT.findall(ch)[-1]
                        if rel and last.startswith("attn_output") and (rel_nodes is None or last in rel_nodes):
                            nxt.append(ch)
                frontier, depth = nxt, depth + 1
        return res


def cname(c):
    if c[0] == "head":
        return f"L{c[1]}H{c[2]}.{c[3]}"
    if c[0] == "mlp":
        return f"mlp-{c[1]}"
    return "lm_head"


def parse_cname(s):
    if s == "lm_head":
        return ("lm_head",)
    if s.startswith("mlp"):
        return ("mlp", int(s[4:]))
    hd, side = s.split(".")
    l, h = hd[1:].split("H")
    return ("head", int(l), int(h), side)


def path_nodes_relevant(path, relevant_nodes):
    """True if every head on the path (all but a wte/wpe/mlp leaf) is a relevant node (D14)."""
    return all(n in relevant_nodes for n in PAT.findall(path) if n.startswith("attn_output") or n.startswith("mlp"))


def relevant_leaf_paths(res):
    """Per consumer: relevant paths that are not further split into a relevant child (the finest relevant paths),
    marked 'distributed' if the path ends in a whole head none of whose children is relevant alone."""
    out = {}
    for c, paths in res.items():
        rel = {p for p, r in paths.items() if r["relevant"]}
        leaves = []
        for p in sorted(rel):
            kids = [q for q in rel if q.startswith(p + "-") and len(PAT.findall(q)) == len(PAT.findall(p)) + 1]
            if not kids:
                whole = PAT.findall(p)[-1].startswith("attn_output")
                leaves.append(dict(path=p, change=paths[p]["change"], distributed=whole))
        out[c] = leaves
    return out
