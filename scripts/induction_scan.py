"""Quick induction / previous-token / copy scan of a small TransformerLens model on repeated random tokens
(the standard test: <bos> + r + r, r = 25 random tokens). Prints per-head induction and previous-token scores, the
loss on the second half vs the first (in-context learning signal), and per-head OV copy scores on the sampled tokens.
usage: induction_scan.py <model name> [...]"""
import sys, json
from pathlib import Path
import torch
from transformer_lens import HookedTransformer
torch.set_grad_enabled(False); torch.manual_seed(0)
ROOT = Path(__file__).resolve().parents[1]
out = {}
for name in sys.argv[1:]:
    m = HookedTransformer.from_pretrained(name, device="cpu"); m.eval()
    T, B = 25, 64
    import os
    if os.environ.get("SIMPLE") == "1":  # common simple words (in-distribution for TinyStories), single tokens only
        words = (" the a and was he she it they cat dog ball tree house mom dad girl boy sun day big little happy sad play "
                 "run jump fun toy park friend red blue green box car bird fish cake water room bed door book game time "
                 "home school food apple flower star moon rain hat shoe bag cup milk bear duck frog lion king queen "
                 "garden sky road hill river rock").split()
        pool = [t for t in {m.to_single_token(" " + w) if len(m.to_tokens(" " + w, prepend_bos=False)[0]) == 1 else None for w in words} if t is not None]
        pool = torch.tensor(pool)
        r = torch.stack([pool[torch.randperm(len(pool))[:T]] for _ in range(B)])
    else:
        r = torch.randint(1000, 10000, (B, T))
    toks = torch.cat([torch.full((B, 1), m.tokenizer.bos_token_id if m.tokenizer.bos_token_id is not None else 0), r, r], 1)
    lg, cache = m.run_with_cache(toks, names_filter=lambda n: n.endswith("hook_pattern"))
    lp = lg.log_softmax(-1)[:, :-1].gather(-1, toks[:, 1:].unsqueeze(-1)).squeeze(-1)
    loss_first, loss_second = -lp[:, :T].mean().item(), -lp[:, T + 1:].mean().item()
    ind, prev, bos = {}, {}, {}
    for l in range(m.cfg.n_layers):
        pat = cache[f"blocks.{l}.attn.hook_pattern"]
        for h in range(m.cfg.n_heads):
            p = pat[:, h]
            q = torch.arange(T + 1, 2 * T + 1)           # second-copy positions
            ind[f"L{l}H{h}"] = p[:, q, q - T + 1].mean().item()   # key = token after the earlier occurrence
            qq = torch.arange(2, 2 * T + 1)
            prev[f"L{l}H{h}"] = p[:, qq, qq - 1].mean().item()
            bos.setdefault(f"L{l}H{h}", p[:, 1:, 0].mean().item())
    # OV copy score on 200 sampled tokens (LayerNorm approximated by unit norm, as in P3)
    ids = torch.randint(1000, 10000, (200,))
    E = m.W_E[ids]; E = (E - E.mean(-1, keepdim=True)); E = E / E.norm(dim=-1, keepdim=True) * m.cfg.d_model ** 0.5
    copy = {}
    for l in range(m.cfg.n_layers):
        for h in range(m.cfg.n_heads):
            A = E @ m.W_V[l, h] @ m.W_O[l, h] @ m.W_U[:, ids]
            copy[f"L{l}H{h}"] = (A.argmax(-1) == torch.arange(len(ids))).float().mean().item()
    top = lambda d: [(k, round(v, 3)) for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:5]]
    out[name] = dict(loss_first_half=round(loss_first, 3), loss_second_half=round(loss_second, 3),
                     top_induction=top(ind), top_prev_token=top(prev), top_copy=top(copy), top_bos_sink=top(bos))
    print(name, json.dumps(out[name]), flush=True)
import os
json.dump(out, open(ROOT / "notes" / "realmodel" / "results" / ("induction_scan_simple.json" if os.environ.get("SIMPLE") == "1" else "induction_scan.json"), "w"), indent=1)
