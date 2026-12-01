"""P3: do named primitives describe GPT-2 small's induction-circuit heads? (notes/primitives/experiment_log.md)

Domain: <|endoftext|> + s + s, s = n distinct words from K=10, mixed periods n in {3,4,5}.
For each head: (a) attention mass on each primitive's target set; (b) OV copy score on the 10 words;
(c) behaviour when the head's attention pattern is replaced by the primitive's hard pattern (alone and jointly).
"""
import itertools
import json
import random
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
torch.set_grad_enabled(False)
torch.set_num_threads(4)
from transformer_lens import HookedTransformer  # noqa: E402

model = HookedTransformer.from_pretrained("gpt2", device="cpu")
model.eval()
WORDS = [" cat", " dog", " house", " tree", " car", " book", " water", " river", " stone", " bird"]
ids = torch.tensor([model.to_single_token(w) for w in WORDS])
bos = model.tokenizer.bos_token_id
PREV = ["L4H11", "L3H7", "L2H2"]
IND = ["L5H5", "L6H9", "L7H10", "L5H1", "L10H7", "L10H11"]
HEADS = PREV + IND
lh = lambda s: tuple(map(int, s[1:].split("H")))

rng = random.Random(0)
domains = {}
for n in (3, 4, 5):
    seqs = list(itertools.permutations(range(10), n))
    if len(seqs) > 3000:
        seqs = rng.sample(seqs, 3000)
    toks = torch.tensor([[bos] + [ids[i].item() for i in s] * 2 for s in seqs])
    second = list(range(n + 1, 2 * n))
    target = torch.tensor([[s[p - n] for p in second] for s in seqs])  # index of the word that should come next
    domains[n] = dict(toks=toks, seqs=seqs, second=second, target=target)


def targets(name, toks, n):
    """hard target set per (query, key): [T, T] bool for one sequence batch (same for all sequences of period n except
    the token-dependent induction set, which is computed per sequence) -> returns [B, T, T]."""
    B, T = toks.shape
    q = torch.arange(T).view(T, 1)
    k = torch.arange(T).view(1, T)
    causal = (k <= q)
    if name == "offset1":
        m = (k == q - 1)
    elif name.startswith("offset"):
        d = int(name[6:])
        m = (k == q - d)
    elif name == "bos":
        m = (k == 0).expand(T, T)
    elif name == "uniform":
        m = causal
    elif name == "induction":  # key whose previous token equals my token: eq o offset(1)
        prev_tok = torch.cat([torch.full((B, 1), -1), toks[:, :-1]], 1)   # token at k-1
        return (prev_tok.view(B, 1, T) == toks.view(B, T, 1)) & causal.view(1, T, T)
    return (m & causal).view(1, T, T).expand(B, T, T)


def attn_mass(pattern, tset, qpos):
    return (pattern * tset).sum(-1)[:, qpos].mean().item()


res = dict(words=WORDS, heads={}, behaviour={})
t0 = time.perf_counter()
# (a) attention mass
for n, D in domains.items():
    _, cache = model.run_with_cache(D["toks"][:1000], names_filter=lambda nm: nm.endswith("hook_pattern"))
    tk = D["toks"][:1000]
    for hd in HEADS:
        l, h = lh(hd)
        pat = cache[f"blocks.{l}.attn.hook_pattern"][:, h]
        qpos = D["second"] if hd in IND else list(range(2, tk.shape[1]))
        row = res["heads"].setdefault(hd, {"attention_mass": {}})["attention_mass"]
        for prim in ["offset1", "induction", f"offset{n - 1}", "bos", "uniform"]:
            key = prim if prim != f"offset{n - 1}" else "fixed_offset_n-1"
            row.setdefault(key, {})[f"n{n}"] = round(attn_mass(pat, targets(prim, tk, n).float(), qpos), 3)
    # fixed offsets fitted on n=4 applied to other periods (the confound control)
    for hd in IND:
        l, h = lh(hd)
        pat = cache[f"blocks.{l}.attn.hook_pattern"][:, h]
        res["heads"][hd]["attention_mass"].setdefault("offset3_(fits_n4_only)", {})[f"n{n}"] = round(
            attn_mass(pat, targets("offset3", tk, n).float(), D["second"]), 3)

# (b) OV copy score on the 10 words (LayerNorm approximated by unit-norm scaling)
E = model.W_E[ids]
E = (E - E.mean(-1, keepdim=True))
E = E / E.norm(dim=-1, keepdim=True) * (model.cfg.d_model ** 0.5)
WU = model.W_U[:, ids]
for hd in HEADS:
    l, h = lh(hd)
    M = E @ model.W_V[l, h] @ model.W_O[l, h]
    M = (M - M.mean(-1, keepdim=True)); M = M / M.norm(dim=-1, keepdim=True) * (model.cfg.d_model ** 0.5)
    lg = M @ WU                                    # [10 words in, 10 words out]
    diag = lg.diag()
    off = (lg.sum(-1) - diag) / 9
    res["heads"][hd]["ov"] = dict(copy_score=round((lg.argmax(-1) == torch.arange(10)).float().mean().item(), 2),
                                  suppress_score=round((lg.argmin(-1) == torch.arange(10)).float().mean().item(), 2),
                                  diag_minus_off=round((diag - off).mean().item(), 2))


# (c) behaviour: replace attention patterns with hard primitive patterns
def run(D, replace=None, bs=1000):
    preds = []
    for i in range(0, D["toks"].shape[0], bs):
        tk = D["toks"][i:i + bs]
        hooks = []
        for hd, prim in (replace or {}).items():
            l, h = lh(hd)
            tset = targets(prim, tk, None if prim != "offset3" else 3).float()
            empty = tset.sum(-1, keepdim=True) == 0
            tset = torch.where(empty, targets("bos", tk, None).float(), tset)
            newpat = tset / tset.sum(-1, keepdim=True)

            def hook(pattern, hook, h=h, newpat=newpat):
                pattern[:, h] = newpat
                return pattern
            hooks.append((f"blocks.{l}.attn.hook_pattern", hook))
        lg = model.run_with_hooks(tk, fwd_hooks=hooks)
        preds.append(lg[:, D["second"]][:, :, ids].argmax(-1))
    return torch.cat(preds)


configs = {"prev-token L4H11 := offset1": {"L4H11": "offset1"}}
for hd in IND[:4]:
    configs[f"{hd} := induction (eq o offset1)"] = {hd: "induction"}
    configs[f"{hd} := offset3 (fixed)"] = {hd: "offset3"}
configs["all 5 main heads := primitives"] = {"L4H11": "offset1", **{hd: "induction" for hd in IND[:4]}}
configs["4 induction heads := offset3 (fixed)"] = {hd: "offset3" for hd in IND[:4]}
configs["4 induction heads := uniform (control)"] = {hd: "uniform" for hd in IND[:4]}
for n, D in domains.items():
    base = run(D)
    res["behaviour"].setdefault("model_accuracy", {})[f"n{n}"] = round((base == D["target"]).float().mean().item(), 4)
    for name, rep in configs.items():
        p = run(D, rep)
        r = res["behaviour"].setdefault(name, {})
        r[f"n{n}"] = dict(agreement=round((p == base).all(-1).float().mean().item(), 4),
                          accuracy=round((p == D["target"]).float().mean().item(), 4))
    print(f"n={n} done {time.perf_counter() - t0:.0f}s", flush=True)

res["seconds"] = round(time.perf_counter() - t0, 1)
out = ROOT / "notes" / "primitives" / "results"
out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / "P3_gpt2_induction.json", "w"), indent=1)
print(json.dumps(res, indent=1))
