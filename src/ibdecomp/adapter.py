"""Runtime patches that let the unmodified decompiler code run on converted InterpBench models.

Import this module BEFORE importing any decompiler module:
    import ibdecomp.adapter  # noqa
It
  1. puts crasp/scripts/patching on sys.path and stubs the missing `my_paths` module,
  2. wraps GPT2LMHeadModel.from_pretrained so converted models load with eager attention, identity
     LayerNorms (IdLN), and the bidirectional / dummy-token attention mask,
  3. registers tasks named `ib<case_id>` in patching_data's task dispatch.
"""
from __future__ import annotations

import json
import random
import sys
import types
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import IterableDataset

ROOT = Path(__file__).resolve().parents[2]
DECOMP = ROOT / "external" / "decompiling_transformers"  # original upstream, tagged huang2026-original (reference)
DECOMP_OURS = ROOT / "external" / "decompiling_transformers_ours"  # git worktree, branch selective-ln (modified)
DECOMP_PRIMS = ROOT / "external" / "decompiling_transformers_prims"  # git worktree, branch new-primitives (from selective-ln)
# Which decompiler code to run: IB_DECOMPILER=original (default), ours (selective LN) or prims (ours + extended
# primitive library, sub-project P). Saved models always live in the original.
import os as _os  # noqa: E402

DECOMPILER = _os.environ.get("IB_DECOMPILER", "original")
assert DECOMPILER in ("original", "ours", "prims"), DECOMPILER
PATCHING = {"original": DECOMP, "ours": DECOMP_OURS, "prims": DECOMP_PRIMS}[DECOMPILER] / "crasp" / "scripts" / "patching"
SAVED_MODELS = DECOMP / "share" / "saved_models"

if str(PATCHING) not in sys.path:
    sys.path.insert(0, str(PATCHING))
if "my_paths" not in sys.modules:
    mp = types.ModuleType("my_paths")
    mp.path_to_saved_model = str(SAVED_MODELS)
    mp.output_dir = str(ROOT / "runs")
    for k in ["SUBMIT_HOST", "CONDA_PATH", "CONDA_ENV", "REMOTE_SCRIPT_PATH", "HISTORY_FILE",
              "RUNNING_EXPERIMENTS_FILE", "CACHE_DIR", "USER_NAME", "SUBMIT_REQUIREMENTS", "UNIVERSE"]:
        setattr(mp, k, "")
    sys.modules["my_paths"] = mp


class IdLN(nn.Module):
    """Identity 'LayerNorm' exposing the attributes the decompiler reads (weight, bias, eps)."""

    def __init__(self, D):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(D), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(D), requires_grad=False)
        self.eps = 0.0
        self.normalized_shape = (D,)

    def forward(self, x):
        return x


# ---------------------------------------------------------------- model loading
from transformers import GPT2LMHeadModel  # noqa: E402

_orig_from_pretrained = GPT2LMHeadModel.from_pretrained.__func__


def _patched_from_pretrained(cls, path, *args, **kwargs):
    kwargs.setdefault("attn_implementation", "eager")
    model = _orig_from_pretrained(cls, path, *args, **kwargs)
    cfg = model.config
    if getattr(cfg, "ib_case", None) is not None:
        patch_ib_model_(model)
    return model


def patch_ib_model_(model):
    cfg = model.config
    D = cfg.n_embd
    tr = model.transformer
    for blk in tr.h:
        blk.ln_1 = IdLN(D)
        blk.ln_2 = IdLN(D)
    tr.ln_f = IdLN(D)
    P = cfg.n_positions
    mask = torch.tril(torch.ones(P, P, dtype=torch.bool))
    if getattr(cfg, "ib_bidirectional", False):
        mask = torch.ones(P, P, dtype=torch.bool)
        j = cfg.ib_dummy_index
        mask[:j, j] = False  # nobody attends to the dummy (next-token-shift) token
    for blk in tr.h:
        blk.attn.bias = mask.view(1, 1, P, P).clone()
    return model


GPT2LMHeadModel.from_pretrained = classmethod(_patched_from_pretrained)


# ---------------------------------------------------------------- tasks
import patching_data  # noqa: E402

_orig_get_tok = patching_data.get_tokenizer_for_task
_orig_get_ds = patching_data.get_dataset_for_task


def find_model_dir(task: str) -> Path:
    cands = sorted(SAVED_MODELS.glob(f"{task}-*"))
    cands = [c for c in cands if (c / "ib_meta.json").exists()]
    assert len(cands) == 1, f"expected exactly one converted model for {task}, got {cands}"
    return cands[0]


def is_ib_task(task: str) -> bool:
    import re
    return re.fullmatch(r"ib\d+[a-z]*", task) is not None


def ib_meta(task: str) -> dict:
    return json.load(open(find_model_dir(task) / "ib_meta.json"))


class IBDataset(IterableDataset):
    """Full-length InterpBench inputs, laid out for the decompiler's next-token metric."""

    BCE = False

    def __init__(self, tokenizer, task: str, seed: int | None = None):
        from .cases import load_case

        self.tokenizer = tokenizer
        self.meta = ib_meta(task)
        self.case = load_case(self.meta["case_id"])
        self.rng = random.Random(seed)
        self.val_to_tlid = {v: i for i, v in enumerate(self.case.token_map)}
        self.out_val_to_id = {v: gid for v, gid in zip(self.case.out_values, self.meta["out_idx_to_id"])}
        self.n = self.meta["n_tokens"]

    def make(self, x):
        t = self.tokenizer
        tl_in_to_id = self.meta["tl_in_to_id"]
        ys = self.case.label(x)
        inst = [t.bos_token_id] + [tl_in_to_id[self.val_to_tlid[v]] for v in x] + [t.eos_token_id]
        none_id = self.meta["out_idx_to_id"][0] if self.meta.get("none_policy", "mask") == "class0" else t.pad_token_id
        lab = [t.pad_token_id, t.pad_token_id] + [self.out_val_to_id.get(y, t.pad_token_id) if y is not None else none_id for y in ys]
        pos = list(range(self.n + 1)) + [self.meta["n_ctx"]]
        return inst, pos, lab

    def __iter__(self):
        while True:
            yield self.make(self.case.sample_input(self.rng))


class GPT2IndDataset(IterableDataset):
    """R2: GPT-2 small induction domain. <bos> + s + s, s = n distinct words (n mixed over the periods in the meta);
    labels only where induction determines the next token (the second copy), padded elsewhere."""

    BCE = False

    def __init__(self, tokenizer, meta, seed=None):
        self.tokenizer, self.meta = tokenizer, meta
        self.rng = random.Random(seed)
        self.K = len(meta["words"])

    def make(self, s):
        t = self.tokenizer
        n = len(s)
        inst = [t.bos_token_id] + list(s) * 2
        lab = [t.pad_token_id] * (n + 2) + inst[n + 2:]
        return inst, list(range(len(inst))), lab

    def __iter__(self):
        while True:
            n = self.rng.choice(self.meta["periods"])
            yield self.make(self.rng.sample(range(self.K), n))


def gpt2_meta(task="gpt2ind"):
    return json.load(open(SAVED_MODELS / "gpt2ind-@12l12h64d" / "gpt2_meta.json"))


def _get_tok(task, max_test_length):
    if task == "gpt2ind":
        return patching_data.customTokenizer(gpt2_meta()["vocab_names"])
    if is_ib_task(task):
        return patching_data.customTokenizer(ib_meta(task)["vocab_names"])
    return _orig_get_tok(task, max_test_length)


def _get_ds(task, tokenizer, train_length_range, max_test_length, other_config):
    if task == "gpt2ind":
        seed = (other_config or {}).get("seed") if isinstance(other_config, dict) else None
        return GPT2IndDataset(tokenizer, gpt2_meta(), seed)
    if is_ib_task(task):
        seed = (other_config or {}).get("seed") if isinstance(other_config, dict) else None
        return IBDataset(tokenizer, task, seed)
    return _orig_get_ds(task, tokenizer, train_length_range, max_test_length, other_config)


patching_data.get_tokenizer_for_task = _get_tok
patching_data.get_dataset_for_task = _get_ds
