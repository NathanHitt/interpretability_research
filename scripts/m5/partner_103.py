"""M5 abstraction check on 103 (swap consecutive pairs): replace layer-2 heads' attention by the closed-form function
partner(i) = i+1 (i odd, not last) / i-1 (i even) / i (last), hard one-hot, and measure answer agreement with the network.
Variants: L2H0 only (the program's head); all four layer-2 heads."""
import math, sys, torch, importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb)
c, sd, cfg, toks = lb.i5.setup("103"); M = lb.TLForward(sd, cfg); T = toks.shape[1]
def partner(i):
    return i if (i == T - 1 or i == 0) else (i + 1 if i % 2 == 1 else i - 1)
P = torch.zeros(T, T)
for i in range(T): P[i, partner(i)] = 1.0
def run(tk, replace=()):
    x = M.embed(tk)
    for l in range(M.L):
        p = f"blocks.{l}."
        q = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_Q"]) + sd[p+"attn.b_Q"]
        k = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_K"]) + sd[p+"attn.b_K"]
        v = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_V"]) + sd[p+"attn.b_V"]
        A = (torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])).softmax(-1)
        if l == 2:
            for h in replace: A[:, h] = P
        ho = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", A, v), sd[p+"attn.W_O"])
        x = M.finish_layer(l, x, ho)
    return M.logits(x)[:, 1:].argmax(-1)
with torch.no_grad():
    base = run(toks)
    tgt = toks[:, 1:].clone(); idx = torch.tensor([partner(i) for i in range(1, T)]); tgt = toks[:, idx]
    print("N", toks.shape[0], "network = swap-pairs rule:", (base == tgt).float().mean().item(), "(token ids vs output ids may differ)")
    for rep in [(0,), (0, 1, 2, 3)]:
        a = run(toks, rep)
        print(f"layer-2 heads {rep} := partner(q): agreement with network {(a == base).float().mean().item():.5f}, per-sequence {(a == base).all(1).float().mean().item():.5f}")
