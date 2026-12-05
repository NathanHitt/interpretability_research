"""M5-D: lossless-rewrite checks on the network (TL, exact). Each rewrite replaces one component by a closed form and
reports answer agreement with the unmodified network (per position / per sequence), over all inputs in the dataset.
  attention := hard pattern given by a function of (q position, k position, tokens)
  MLP output := mean output per key (a table on a few named variables) -> lossless iff agreement ~1"""
import math, sys, torch, importlib.util
from pathlib import Path
ARGS = sys.argv[1:]
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb)

def make(name):
    c, sd, cfg, toks = lb.i5.setup(name); M = lb.TLForward(sd, cfg)
    def run(tk, att=None, mlp=None, record=False):
        x = M.embed(tk); T = tk.shape[1]; rec = {}
        for l in range(M.L):
            p = f"blocks.{l}."
            q = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_Q"]) + sd[p+"attn.b_Q"]
            k = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_K"]) + sd[p+"attn.b_K"]
            v = torch.einsum("bpd,hde->bphe", x, sd[p+"attn.W_V"]) + sd[p+"attn.b_V"]
            s = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg["d_head"])
            if M.causal: s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
            A = s.softmax(-1)
            for (l_, h_), fn in (att or {}).items():
                if l_ == l: A[:, h_] = fn(tk)
            ho = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", A, v), sd[p+"attn.W_O"])
            xm = x + ho.sum(2) + sd[p+"attn.b_O"]
            m = M.act(xm @ sd[p+"mlp.W_in"] + sd[p+"mlp.b_in"]) @ sd[p+"mlp.W_out"] + sd[p+"mlp.b_out"]
            if record: rec[l] = m
            if mlp and l in mlp: m = mlp[l]
            x = xm + m
        return M.logits(x)[:, 1:].argmax(-1), rec
    return toks, run, M

def table(m, key):           # mean of m [B,T,d] per integer key [B,T]
    B, T, d = m.shape; u, inv = key.reshape(-1).unique(return_inverse=True)
    tab = torch.zeros(len(u), d).index_add_(0, inv, m.reshape(-1, d)) / torch.bincount(inv).float()[:, None]
    return tab[inv].reshape(B, T, d), len(u)

def report(label, a, base, rows=None):
    print(f"  {label}{'' if rows is None else f' [{rows} rows]'}: per position {(a == base).float().mean().item():.5f}, "
          f"per sequence {(a == base).all(1).float().mean().item():.5f}", flush=True)

def shift_pattern(tk, off, T):         # hard attention to position i+off (clamped to [0, i])
    P = torch.zeros(T, T)
    for i in range(T): P[i, min(max(i + off, 0), T - 1)] = 1
    return P.expand(tk.shape[0], T, T)

torch.set_grad_enabled(False)
if "19n" in ARGS:
    toks, run, M = make("19n"); T = toks.shape[1]; base, rec = run(toks, record=True)
    print("19n (dedupe consecutive), N", toks.shape[0])
    report("L0H0 := previous token (hard, offset -1)", run(toks, att={(0, 0): lambda tk: shift_pattern(tk, -1, T)})[0], base)
    prev = torch.cat([toks[:, :1], toks[:, :-1]], 1); pos = torch.arange(T).expand_as(toks)
    for lab, key in [("tok", toks), ("tok, prev tok", toks * 100 + prev), ("tok == prev tok", (toks == prev).long()),
                     ("tok, tok == prev", toks * 2 + (toks == prev).long()), ("tok, pos", toks * 100 + pos)]:
        v, n = table(rec[0], key); report(f"MLP0 := table[{lab}]", run(toks, mlp={0: v})[0], base, n)
if "103" in ARGS:
    toks, run, M = make("103"); T = toks.shape[1]; base, rec = run(toks, record=True)
    print("103 (swap consecutive pairs), N", toks.shape[0])
    pos = torch.arange(T).expand_as(toks); par = (pos % 2)
    for l in range(M.L):
        for lab, key in [("tok", toks), ("pos", pos), ("pos parity", par), ("tok, pos parity", toks * 2 + par), ("tok, pos", toks * 100 + pos)]:
            v, n = table(rec[l], key); report(f"MLP{l} := table[{lab}]", run(toks, mlp={l: v})[0], base, n)
if "103combo" in ARGS:
    toks, run, M = make("103"); T = toks.shape[1]; base, rec = run(toks, record=True)
    pos = torch.arange(T).expand_as(toks); one = torch.zeros_like(toks)
    def partner(i): return i if (i == T - 1 or i == 0) else (i + 1 if i % 2 == 1 else i - 1)
    P = torch.zeros(T, T)
    for i in range(T): P[i, partner(i)] = 1
    pat = lambda tk: P.expand(tk.shape[0], T, T)
    v2c, _ = table(rec[2], one); report("MLP2 := one constant", run(toks, mlp={2: v2c})[0], base, 1)
    v0, _ = table(rec[0], pos); v1, _ = table(rec[1], pos)
    a, _ = run(toks, att={(2, h): pat for h in range(4)}, mlp={0: v0, 1: v1, 2: v2c})
    report("ALL: MLP0,MLP1 := table[pos], MLP2 := const, layer-2 heads := partner", a, base, "10+10+1")
    report("  same, vs the swap rule itself", a, toks[:, [partner(i) for i in range(1, T)]])
if "19ncombo" in ARGS:
    toks, run, M = make("19n"); T = toks.shape[1]; base, rec = run(toks, record=True)
    prev = torch.cat([toks[:, :1], toks[:, :-1]], 1)
    v, n = table(rec[0], toks * 100 + prev)
    report("L0H0 := prev (hard) + MLP0 := table[tok, prev]", run(toks, att={(0, 0): lambda tk: shift_pattern(tk, -1, T)}, mlp={0: v})[0], base, n)
