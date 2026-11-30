"""E003a / H7: which input route does an attention head use? (token-matching vs position-matching vs both)

Runs on the ORIGINAL InterpBench model (TransformerLens weights, plain-torch forward), exhaustively over all inputs
when feasible. For one head (layer L, head H) we intervene ONLY on that head's query/key inputs:
  * tok-ablate : replace the token-embedding part of the q/k input by its mean over the data
  * pos-ablate : replace the position-embedding part by its mean over positions
  * both       : both of the above
  * pos-shuffle: give q/k a randomly permuted position embedding (position info present but wrong)
  * q-only / k-only variants of the above
and also look at the head's attention pattern directly (self vs same-token-elsewhere vs other).

Works for layer-0 heads (input = token emb + pos emb). usage: python scripts/h7_path_test.py <case> <layer> <head>
"""
import itertools
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ibdecomp.cases import load_case  # noqa: E402

torch.set_grad_enabled(False)
cid, LAYER, HEAD = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
assert LAYER == 0, "this script handles layer-0 heads (q/k input = tok emb + pos emb)"
c = load_case(cid)
sd, cfg = c.load_ll()
act = {"gelu": F.gelu, "gelu_new": lambda z: F.gelu(z, approximate="tanh"), "relu": F.relu}[cfg["act_fn"]]

vocab = c.vocab
n = c.n_tokens
if len(vocab) ** n <= 300_000:
    xs = [list(x) for x in itertools.product(vocab, repeat=n)]
    exhaustive = True
else:
    rng = random.Random(0)
    xs = [c.sample_input(rng) for _ in range(50_000)]
    exhaustive = False
bos = c.token_map.index("BOS")
toks = torch.tensor([[bos] + [c.token_map.index(v) for v in x] for x in xs])
B, T = toks.shape
gold = [c.label(x) for x in xs]
out_index = {v: i for i, v in enumerate(c.out_values)}

E_tok = sd["embed.W_E"][toks]  # [B,T,d]
E_pos = sd["pos_embed.W_pos"][:T].unsqueeze(0).expand(B, T, -1)
mean_tok = E_tok[:, 1:].reshape(-1, E_tok.shape[-1]).mean(0)  # mean over real (non-BOS) tokens
mean_pos = sd["pos_embed.W_pos"][1:T].mean(0)


def forward(qk_override=None, return_attn=False):
    """qk_override(layer0 head) -> (q_in, k_in) replacing that head's q/k input."""
    x = E_tok + E_pos
    attn_out = None
    for l in range(cfg["n_layers"]):
        p = f"blocks.{l}."
        q_in = k_in = x
        qs, ks = [], []
        for h in range(cfg["n_heads"]):
            qi, ki = q_in, k_in
            if l == LAYER and h == HEAD and qk_override is not None:
                qi, ki = qk_override()
            qs.append(qi @ sd[p + "attn.W_Q"][h] + sd[p + "attn.b_Q"][h])
            ks.append(ki @ sd[p + "attn.W_K"][h] + sd[p + "attn.b_K"][h])
        q = torch.stack(qs, 2)
        k = torch.stack(ks, 2)
        v = torch.einsum("bpd,hde->bphe", x, sd[p + "attn.W_V"]) + sd[p + "attn.b_V"]
        s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])
        if cfg["attention_dir"] == "causal":
            s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        a = s.softmax(-1)
        if l == LAYER:
            attn_out = a[:, HEAD]
        z = torch.einsum("bhqk,bkhe->bqhe", a, v)
        x = x + torch.einsum("bqhe,hed->bqd", z, sd[p + "attn.W_O"]) + sd[p + "attn.b_O"]
        x = x + act(x @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]
    logits = x @ sd["unembed.W_U"] + sd["unembed.b_U"]
    return (logits, attn_out) if return_attn else logits


def score(logits):
    pred = logits[:, 1:].argmax(-1).tolist()
    ok = tot = seq_ok = 0
    for p, g in zip(pred, gold):
        good = True
        for pi, gi in zip(p, g):
            if gi is None:
                continue
            tot += 1
            hit = c.out_values[pi] == gi
            ok += hit
            good &= hit
        seq_ok += good
    return ok / tot, seq_ok / len(gold)


base_logits, base_attn = forward(return_attn=True)
base_pred = base_logits[:, 1:].argmax(-1)
perm = torch.stack([torch.randperm(T - 1) + 1 for _ in range(B)])  # shuffle real positions per sequence
E_pos_shuf = torch.cat([E_pos[:, :1], sd["pos_embed.W_pos"][perm]], 1)

T_ = lambda: E_tok + E_pos  # noqa: E731
interventions = {
    "none": None,
    "tok-ablate (q,k)": lambda: (mean_tok + E_pos,) * 2,
    "pos-ablate (q,k)": lambda: (E_tok + mean_pos,) * 2,
    "both-ablate (q,k)": lambda: (mean_tok + mean_pos + 0 * E_tok,) * 2,
    "pos-shuffle (q,k)": lambda: (E_tok + E_pos_shuf,) * 2,
    "tok-ablate q only": lambda: (mean_tok + E_pos, T_()),
    "tok-ablate k only": lambda: (T_(), mean_tok + E_pos),
    "pos-ablate q only": lambda: (E_tok + mean_pos, T_()),
    "pos-ablate k only": lambda: (T_(), E_tok + mean_pos),
}
res = {}
for name, f in interventions.items():
    lg, at = forward(f, return_attn=True)
    acc, seq = score(lg)
    agree = (lg[:, 1:].argmax(-1) == base_pred).float().mean().item()
    tv = 0.5 * (at[:, 1:] - base_attn[:, 1:]).abs().sum(-1).mean().item()  # mean total-variation shift of attention rows
    res[name] = dict(pos_acc=round(acc, 4), seq_acc=round(seq, 4), agree_with_orig=round(agree, 4), attn_TV_shift=round(tv, 4))
    print(f"{name:22s} pos-acc {acc:.4f}  seq-acc {seq:.4f}  agree-with-model {agree:.4f}  attention shift (TV) {tv:.3f}")

# attention pattern anatomy on real inputs: where does each query's mass go?
tok_ids = toks
self_m = same_tok_m = bos_m = other_m = 0.0
cnt = 0
for qpos in range(1, T):
    row = base_attn[:, qpos]  # [B, T]
    same = (tok_ids == tok_ids[:, qpos:qpos + 1])
    same[:, qpos] = False
    self_m += row[:, qpos].sum().item()
    same_tok_m += (row * same).sum().item()
    bos_m += row[:, 0].sum().item()
    cnt += B
other_m = cnt - self_m - same_tok_m - bos_m
anat = dict(self=self_m / cnt, same_token_elsewhere=same_tok_m / cnt, bos=bos_m / cnt, other=other_m / cnt)
print("attention anatomy (mean mass per query):", {k: round(v, 4) for k, v in anat.items()})

# which score term builds the pattern? decompose q.k into tok/pos x tok/pos (biases folded into a 'const' term)
p = f"blocks.{LAYER}."
WQ, WK, bQ, bK = sd[p + "attn.W_Q"][HEAD], sd[p + "attn.W_K"][HEAD], sd[p + "attn.b_Q"][HEAD], sd[p + "attn.b_K"][HEAD]
qt, qp = E_tok @ WQ, E_pos @ WQ + bQ
kt, kp = E_tok @ WK, E_pos @ WK + bK
terms = {"tok.tok": (qt, kt), "tok(q).pos(k)": (qt, kp), "pos(q).tok(k)": (qp, kt), "pos.pos": (qp, kp)}
term_stats = {}
for name, (qq, kk) in terms.items():
    s = torch.einsum("bqe,bke->bqk", qq, kk) / math.sqrt(cfg["d_head"])
    if cfg["attention_dir"] == "causal":
        s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
    a = s.softmax(-1)
    tv = 0.5 * (a[:, 1:] - base_attn[:, 1:]).abs().sum(-1).mean().item()
    sf = s.masked_fill(torch.isinf(s), float("nan"))
    spread = torch.nanmean((sf - torch.nanmean(sf, -1, keepdim=True)).abs()).item()
    term_stats[name] = dict(pattern_TV_vs_actual_if_alone=round(tv, 4), mean_abs_score_variation=round(spread, 3))
    print(f"score term {name:14s}: attention from this term alone differs from actual by TV {tv:.3f}; mean |score variation| {spread:.2f}")

out = dict(case=cid, layer=LAYER, head=HEAD, exhaustive=exhaustive, n_inputs=B, interventions=res, attention_anatomy=anat, score_terms=term_stats)
o = ROOT / "runs" / "E003" / f"h7_case{cid}_L{LAYER}H{HEAD}.json"
o.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(o, "w"), indent=1)
print("saved", o)
