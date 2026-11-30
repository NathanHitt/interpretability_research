"""Ground-truth circuit nodes for InterpBench cases (from edges.pkl) and comparison with a pruned D-RASP config."""
from __future__ import annotations

import pickle
import re

from .cases import HF_DIR

HEAD_RE = re.compile(r"blocks\.(\d+)\.(?:attn\.hook_result|hook_[qkv]_input|attn\.hook_[qkv])\[(\d+)\]")
MLP_RE = re.compile(r"blocks\.(\d+)\.hook_mlp_(?:in|out)")


def gt_nodes(case_id: str) -> dict:
    edges = pickle.load(open(HF_DIR / case_id / "edges.pkl", "rb"))
    heads, mlps = set(), set()
    for e in edges:
        for n in e:
            m = HEAD_RE.search(n)
            if m:
                heads.add((int(m.group(1)), int(m.group(2))))
            m = MLP_RE.search(n)
            if m:
                mlps.add(int(m.group(1)))
    return {"heads": sorted(heads), "mlps": sorted(mlps)}


PATH_TOKEN_RE = re.compile(r"attn_output-(\d+)-(\d+)|mlp-(\d+)")


def pruned_nodes(cfg: dict) -> dict:
    """Heads / MLPs that survive in a stage-3 (or any stage) pruned config (string or int keys)."""
    heads, mlps = set(), set()

    def scan(s):
        for m in PATH_TOKEN_RE.finditer(s):
            if m.group(1) is not None:
                heads.add((int(m.group(1)), int(m.group(2))))
            else:
                mlps.add(int(m.group(3)))

    for layer, d in cfg.items():
        if str(layer) == "lm_head":
            for s in d:
                scan(s)
            continue
        for key in ("q", "k", "v", "qk"):
            for head, srcs in d.get(key, {}).items():
                for s in srcs:
                    for x in (s if isinstance(s, (list, tuple)) else [s]):
                        scan(x)
        for s in d.get("mlp", []):
            scan(s)
            mlps.add(int(layer))
    return {"heads": sorted(heads), "mlps": sorted(mlps)}


def compare(case_id: str, cfg: dict) -> dict:
    g, p = gt_nodes(case_id), pruned_nodes(cfg)
    out = {"gt": g, "pruned": p}
    for k in ("heads", "mlps"):
        G, P = set(map(tuple, g[k])) if k == "heads" else set(g[k]), set(map(tuple, p[k])) if k == "heads" else set(p[k])
        out[f"{k}_tp"] = len(G & P)
        out[f"{k}_fp"] = sorted(P - G)
        out[f"{k}_fn"] = sorted(G - P)
    return out
