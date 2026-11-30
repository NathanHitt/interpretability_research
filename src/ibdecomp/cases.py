"""InterpBench case loading without the heavy circuits_benchmark deps (iit / acdc / auto-circuit).

Provides, per case id:
  - the ground-truth RASP program (from InterpBench's case_<id>.py)
  - tracr token map (TL input id order) and output-class values (TL output index order)
  - a sampler for full-length inputs (InterpBench trains only on full-length sequences)
  - the SIIT low-level model (state dict + cfg dict)
"""
from __future__ import annotations

import importlib
import itertools
import json
import pickle
import random
import sys
import types
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
IB_REPO = ROOT / "external" / "InterpBench"
HF_DIR = ROOT / "external" / "hf"
META = HF_DIR / "benchmark_metadata.json"
TRACR_BOS, TRACR_PAD = "BOS", "PAD"


def _install_stubs():
    if "circuits_benchmark.benchmark.tracr_benchmark_case" in sys.modules:
        return
    sys.path.insert(0, str(IB_REPO))

    tbc = types.ModuleType("circuits_benchmark.benchmark.tracr_benchmark_case")

    class TracrBenchmarkCase:  # minimal stand-in for the real base class
        def supports_causal_masking(self):
            return True

        def get_max_seq_len(self):
            return 10

        def get_min_seq_len(self):
            return 4

        def is_trivial(self):
            return False

        def get_name(self):
            return self.__class__.__name__[4:].lower()

        def get_correct_output_for_input(self, input):
            return self.get_program()(input)

    tbc.TracrBenchmarkCase = TracrBenchmarkCase
    sys.modules[tbc.__name__] = tbc
    htt = types.ModuleType("circuits_benchmark.transformers.hooked_tracr_transformer")
    htt.HookedTracrTransformerBatchInput = list
    sys.modules[htt.__name__] = htt
    sys.modules.setdefault("circuits_benchmark.transformers", types.ModuleType("circuits_benchmark.transformers"))


@lru_cache(maxsize=None)
def metadata() -> dict:
    m = json.load(open(META))
    return {c["case_id"]: c for c in m["cases"]}


@dataclass
class IBCase:
    case_id: str
    case: object  # the InterpBench case instance
    program: object  # rasp SOp
    token_map: list  # TL input id -> token value (incl. "BOS", "PAD")
    out_values: list  # TL output index -> value (categorical) ; [] if numerical
    categorical: bool
    causal: bool
    max_seq_len: int  # incl. BOS
    description: str

    @property
    def n_tokens(self) -> int:
        return self.max_seq_len - 1

    @property
    def vocab(self) -> list:
        return sorted(self.case.get_vocab(), key=lambda v: (str(type(v)), v))

    def sample_input(self, rng: random.Random) -> list:
        n = self.n_tokens
        c = self.case
        if hasattr(c, "get_true_input") and hasattr(c, "get_false_input"):
            # balanced samplers (e.g. case 124 / 129) – mimic their sample_data
            return c.get_true_input(n) if rng.random() < 0.5 else c.get_false_input(n)
        return [rng.choice(self.vocab) for _ in range(n)]

    def label(self, inp: list) -> list:
        """Ground-truth RASP output per (non-BOS) position; None where RASP is undefined."""
        return list(self.case.get_correct_output_for_input(inp))

    def load_ll(self):
        d = HF_DIR / self.case_id
        sd = torch.load(d / "ll_model.pth", map_location="cpu", weights_only=True)
        cfg = pickle.load(open(d / "ll_model_cfg.pkl", "rb"))
        if not isinstance(cfg, dict):  # some cases pickle a HookedTransformerConfig
            cfg = cfg.to_dict()
        return sd, cfg


@lru_cache(maxsize=None)
def load_case(case_id: str) -> IBCase:
    _install_stubs()
    from tracr.compiler import basis_inference, nodes, rasp_to_graph
    from tracr.craft import bases
    from tracr.rasp import rasp

    mod = importlib.import_module(f"circuits_benchmark.benchmark.cases.case_{case_id}")
    case = getattr(mod, f"Case{case_id}")()
    rasp.RASPExpr._ids = itertools.count(1)
    prog = case.get_program()
    vocab = case.get_vocab()
    msl = case.get_max_seq_len()
    ex = rasp_to_graph.extract_rasp_graph(prog)
    g, sink = ex.graph, ex.sink
    basis_inference.infer_bases(g, sink, vocab, msl - 1)
    categorical = bool(rasp.is_categorical(sink[nodes.EXPR]))
    out_values = [d.value for d in sorted(sink[nodes.OUTPUT_BASIS])] if categorical else []
    tok_space = bases.VectorSpaceWithBasis.from_values(
        rasp.tokens.label, g.nodes[rasp.tokens.label][nodes.VALUE_SET].union({TRACR_BOS, TRACR_PAD})
    )
    token_map = [d.value for d in tok_space.basis]
    md = metadata()[case_id]
    return IBCase(
        case_id=case_id,
        case=case,
        program=prog,
        token_map=token_map,
        out_values=out_values,
        categorical=categorical,
        causal=case.supports_causal_masking(),
        max_seq_len=msl,
        description=md["task_description"],
    )


def program_source(case_id: str) -> str:
    return (IB_REPO / "circuits_benchmark" / "benchmark" / "cases" / f"case_{case_id}.py").read_text()


def tl_forward(sd: dict, cfg: dict, toks: torch.Tensor) -> torch.Tensor:
    """Plain-torch forward of an InterpBench HookedTransformer (no LN). toks: [B, T] TL ids."""
    import math
    import torch.nn.functional as F

    x = sd["embed.W_E"][toks] + sd["pos_embed.W_pos"][: toks.shape[1]]
    T = toks.shape[1]
    act = {"gelu": F.gelu, "gelu_new": lambda z: F.gelu(z, approximate="tanh"), "relu": F.relu}[cfg["act_fn"]]
    for l in range(cfg["n_layers"]):
        p = f"blocks.{l}."
        q = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_Q"]) + sd[p + "attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_K"]) + sd[p + "attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_V"]) + sd[p + "attn.b_V"]
        s = torch.einsum("bqhe,bkhe->bhqk", q, k)
        if cfg.get("use_attn_scale", True):
            s = s / math.sqrt(cfg["d_head"])
        if cfg["attention_dir"] == "causal":
            s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        a = s.softmax(-1)
        z = torch.einsum("bhqk,bkhe->bqhe", a, v)
        x = x + torch.einsum("bqhe,hed->bqd", z, sd[p + "attn.W_O"]) + sd[p + "attn.b_O"]
        if not cfg.get("attn_only", False):
            h = act(x @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"])
            x = x + h @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]
    return x @ sd["unembed.W_U"] + sd["unembed.b_U"]
