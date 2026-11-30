"""Exact conversion of an InterpBench (TransformerLens, no-LayerNorm) model into an HF GPT2LMHeadModel
that the RASP decompiler (lacoco-lab/decompiling_transformers) can consume.

Design (see notes/code_maps/*.md for why):
  * Residual stream is embedded into D = n_heads * dh' dims:
        x' = [x (d dims), -(sum x) - c, c, 0...]   with constant c = 1 written by wpe.
    x' is always exactly zero-mean, so the decompiler's linearised LayerNorm (x - mean)/sqrt(e^0 + 0)
    is the identity (we swap LayerNorm modules for IdLN with weight 1, bias 0, eps 0).
  * All biases that downstream code ignores (b_Q, b_V, b_U, output-vocab masking) are folded into the
    constant direction c, i.e. they become part of the `wpe` ("pos") path. b_K is dropped (softmax-invariant).
    b_O / b_out stay as c_proj biases (patching.py folds attention c_proj biases into output OA vectors;
    MLP biases are inside the MLP module).
  * Heads are zero-padded to dh' >= d_head; W_Q is rescaled so GPT2's 1/sqrt(dh') matches TL's 1/sqrt(d_head).
  * Shared token vocabulary: input token value v and output value v map to the same id str(v), so the
    decompiler's `inp==out` primitive works. Non-output ids get a large negative constant logit.
  * Next-token shift: the decompiler scores logits[t] vs labels[t+1]; we feed [BOS] x_1..x_n [EOS-dummy]
    with labels [pad, pad, y_1..y_n]. The dummy sits at extra position n_ctx; for bidirectional models its
    key column is masked so nothing attends to it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from .cases import IBCase, load_case

ROOT = Path(__file__).resolve().parents[2]
DECOMP = ROOT / "external" / "decompiling_transformers"
SAVED_MODELS = DECOMP / "share" / "saved_models"  # hard-coded location used by several decompiler scripts

SPECIALS = ["<bos>", "<sep>", "<eos>", "<pad>"]


def tok_name(v) -> str:
    return str(v)


def build_vocab(c: IBCase):
    """Returns (vocab_names, tl_in_to_id, out_idx_to_id, special ids dict)."""
    names = []
    for v in c.token_map:
        if v in ("BOS", "PAD"):
            continue
        n = tok_name(v)
        if n not in names:
            names.append(n)
    for v in c.out_values:
        n = tok_name(v)
        if n not in names:
            names.append(n)
    assert not any(n in SPECIALS for n in names)
    N = len(names)
    ids = {n: i for i, n in enumerate(names)}
    sp = {"bos": N, "sep": N + 1, "eos": N + 2, "pad": N + 3}
    tl_in_to_id = []
    for v in c.token_map:
        if v == "BOS":
            tl_in_to_id.append(sp["bos"])
        elif v == "PAD":
            tl_in_to_id.append(sp["pad"])
        else:
            tl_in_to_id.append(ids[tok_name(v)])
    out_idx_to_id = [ids[tok_name(v)] for v in c.out_values]
    return names, tl_in_to_id, out_idx_to_id, sp


def model_name_for(c: IBCase, cfg: dict, D: int, variant: str = "") -> str:
    return f"ib{c.case_id}{variant}-@{cfg['n_layers']}l{cfg['n_heads']}h{D}d3lr00drop"


TARGET_MARGIN = 10.0  # median top-1 logit margin after temperature scaling


@torch.no_grad()
def logit_stats(c: IBCase, sd, cfg, n=512):
    """Returns (temperature, mask_logit). Temperature T rescales logits so the median top-1 margin is
    TARGET_MARGIN (argmax-preserving; SIIT logits can be ~1e4 which makes the pruning KL ill-conditioned).
    mask_logit is the (post-temperature) negative constant given to non-output vocab ids."""
    import random
    from .cases import tl_forward
    rng = random.Random(123)
    toks = torch.tensor([[c.token_map.index("BOS")] + [c.token_map.index(v) for v in c.sample_input(rng)] for _ in range(n)])
    t = tl_forward(sd, cfg, toks)[:, 1:]
    if t.shape[-1] > 1:
        top2 = t.topk(2, -1).values
        T = float((top2[..., 0] - top2[..., 1]).median()) / TARGET_MARGIN
    else:
        T = 1.0
    m = t.abs().max().item() / T
    return T, float(10 ** math.ceil(math.log10(10 * max(m, 1.0))))


@torch.no_grad()
def convert(case_id: str, out_root: Path = SAVED_MODELS, variant: str = "", sd_dir: Path | None = None) -> Path:
    """variant "" : positions where RASP output is None are masked (excluded from match accuracy)
       variant "n": those positions are kept (placeholder label = output class 0) so the decompiler must
                    reproduce the model's behaviour there too (InterpBench trained on tracr outputs at all positions)."""
    c = load_case(case_id)
    assert c.categorical, f"case {case_id} is numerical; decompiler needs categorical outputs"
    sd, cfg = c.load_ll()
    if sd_dir is not None:  # e.g. planted-mechanism models (scripts/plant.py)
        sd = torch.load(Path(sd_dir) / "ll_model.pth", map_location="cpu", weights_only=True)
    assert cfg.get("normalization_type") is None, "only LN-free models supported"
    L, H, d, dh = cfg["n_layers"], cfg["n_heads"], cfg["d_model"], cfg["d_head"]
    n_ctx = cfg["n_ctx"]
    dhp = max(dh, math.ceil((d + 2) / H))
    D = H * dhp
    names, tl_in_to_id, out_idx_to_id, sp = build_vocab(c)
    V = len(names) + 4

    # residual writer A: R^d -> R^D, constant vector u
    A = torch.zeros(d, D)
    A[:, :d] = torch.eye(d)
    A[:, d] = -1.0
    u = torch.zeros(D)
    u[d] = -1.0
    u[d + 1] = 1.0
    CONST = d + 1

    act = {"gelu": "gelu", "gelu_new": "gelu_new", "relu": "relu"}[cfg["act_fn"]]
    gcfg = GPT2Config(
        vocab_size=V, n_positions=n_ctx + 1, n_embd=D, n_layer=L, n_head=H, n_inner=cfg["d_mlp"],
        activation_function=act, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, layer_norm_epsilon=0.0,
        scale_attn_weights=True, tie_word_embeddings=False,
        bos_token_id=sp["bos"], eos_token_id=sp["eos"], pad_token_id=sp["pad"],
    )
    gcfg.ib_case = case_id
    gcfg.ib_bidirectional = not c.causal
    gcfg.ib_dummy_index = n_ctx
    gcfg.ib_d = d
    gcfg.ib_const_dim = CONST
    model = GPT2LMHeadModel(gcfg)
    model.eval()
    tr = model.transformer

    # embeddings
    tr.wte.weight.zero_()
    W_E = sd["embed.W_E"]
    for tl_id, gid in enumerate(tl_in_to_id):
        tr.wte.weight[gid] = W_E[tl_id] @ A
    tr.wpe.weight.zero_()
    tr.wpe.weight[:n_ctx] = sd["pos_embed.W_pos"][:n_ctx] @ A + u
    tr.wpe.weight[n_ctx] = u

    if cfg.get("use_attn_scale", True):
        tl_scale = cfg.get("attn_scale") or math.sqrt(dh)
    else:
        tl_scale = 1.0
    qscale = math.sqrt(dhp) / tl_scale

    for l in range(L):
        p = f"blocks.{l}."
        blk = tr.h[l]
        Wc = torch.zeros(D, 3 * D)
        for h in range(H):
            cq = slice(h * dhp, h * dhp + dh)
            ck = slice(D + h * dhp, D + h * dhp + dh)
            cv = slice(2 * D + h * dhp, 2 * D + h * dhp + dh)
            Wc[:d, cq] = sd[p + "attn.W_Q"][h] * qscale
            Wc[CONST, cq] = sd[p + "attn.b_Q"][h] * qscale
            Wc[:d, ck] = sd[p + "attn.W_K"][h]  # b_K dropped: adds a per-query constant -> softmax invariant
            Wc[:d, cv] = sd[p + "attn.W_V"][h]
            Wc[CONST, cv] = sd[p + "attn.b_V"][h]
        blk.attn.c_attn.weight.copy_(Wc)
        blk.attn.c_attn.bias.zero_()
        Wo = torch.zeros(D, D)
        for h in range(H):
            Wo[h * dhp: h * dhp + dh] = sd[p + "attn.W_O"][h] @ A
        blk.attn.c_proj.weight.copy_(Wo)
        blk.attn.c_proj.bias.copy_(sd[p + "attn.b_O"] @ A)
        Wi = torch.zeros(D, cfg["d_mlp"])
        Wi[:d] = sd[p + "mlp.W_in"]
        blk.mlp.c_fc.weight.copy_(Wi)
        blk.mlp.c_fc.bias.copy_(sd[p + "mlp.b_in"])
        blk.mlp.c_proj.weight.copy_(sd[p + "mlp.W_out"] @ A)
        blk.mlp.c_proj.bias.copy_(sd[p + "mlp.b_out"] @ A)
        for ln in (blk.ln_1, blk.ln_2):
            ln.weight.fill_(1.0)
            ln.bias.zero_()
    tr.ln_f.weight.fill_(1.0)
    tr.ln_f.bias.zero_()

    T, mask = logit_stats(c, sd, cfg)
    Wu = torch.zeros(V, D)
    Wu[:, CONST] = -mask
    for k, gid in enumerate(out_idx_to_id):
        Wu[gid, :d] = sd["unembed.W_U"][:, k] / T
        Wu[gid, CONST] = sd["unembed.b_U"][k] / T
    model.lm_head.weight.copy_(Wu)

    out = out_root / model_name_for(c, cfg, D, variant)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    meta = dict(
        case_id=case_id, vocab_names=names, tl_in_to_id=tl_in_to_id, out_idx_to_id=out_idx_to_id,
        out_values=[str(v) for v in c.out_values], token_map=[str(v) for v in c.token_map],
        none_policy="class0" if variant == "n" else "mask", sd_dir=str(sd_dir) if sd_dir else None, specials=sp, mask_logit=mask, temperature=T, n_ctx=n_ctx, n_tokens=c.n_tokens, causal=c.causal, d=d, D=D, dh=dh, dhp=dhp,
        description=c.description, ll_cfg={k: cfg[k] for k in ("n_layers", "n_heads", "d_model", "d_head", "d_mlp", "d_vocab", "d_vocab_out", "attention_dir", "act_fn")},
    )
    json.dump(meta, open(out / "ib_meta.json", "w"), indent=1)
    (out / "acc.txt").write_text("1.0\n1.0\n1.0\n")
    return out
