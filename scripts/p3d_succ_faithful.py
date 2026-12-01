"""P3d: is naming L9H1's output line `succ` faithful? Replace L9H1's DIRECT contribution to class-token logits with a
named table (hard succ / graded succ / copy / own OV table), keep everything else real; agreement with GPT-2 with no
intervention (G1) and under swaps of L9H1 with donor prompts (G2)."""
import json, random
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
torch.set_grad_enabled(False)
src = open(ROOT / "scripts" / "p3c_succ_effective.py").read()
src = src[: src.index("ov = {}")]
exec(compile(src, "p3c", "exec"))
L_, H_ = 9, 1
TAU = {"numbers": 3, "weekdays": 1, "months": 2}
prompts, cls_of = [], []
for c, ws in CLASSES.items():
    for k in range(len(ws) - 2):
        prompts.append("".join(ws[k:k + 2])); cls_of.append(c)
    for k in range(len(ws) - 3):
        prompts.append("".join(ws[k:k + 3])); cls_of.append(c)
# group by class and length so batches have equal length
groups = {}
for p, c in zip(prompts, cls_of):
    groups.setdefault((c, len(model.to_tokens(p)[0])), []).append(p)


def tables(c):
    t = ids[c]; n = len(t)
    i = torch.arange(n).view(n, 1); j = torch.arange(n).view(1, n)
    own = unit(unit(eff(t)) @ model.W_V[L_, H_] @ model.W_O[L_, H_]) @ model.W_U[:, t]
    T = {"hard succ": (j == i + 1).float(), "graded succ": torch.where(j > i, torch.exp(-(j - i - 1).float() / TAU[c]), torch.zeros(())),
         "copy": (i == j).float(), "own OV table": own, "none (direct effect removed)": torch.zeros(n, n)}
    return {k: v - v.mean(-1, keepdim=True) for k, v in T.items()}


def run_group(c, toks, donor_perm=None):
    """returns real logits (class tokens) with optional L9H1 swap, L9H1 direct contribution, and its attention/tokens"""
    cls = ids[c]
    _, cache = model.run_with_cache(toks, names_filter=lambda nm: nm in (f"blocks.{L_}.attn.hook_z", f"blocks.{L_}.attn.hook_pattern"))
    z = cache[f"blocks.{L_}.attn.hook_z"]; pat = cache[f"blocks.{L_}.attn.hook_pattern"][:, H_, -1]
    srcz, srcpat, srctok = z, pat, toks
    hooks = []
    if donor_perm is not None:
        srcz, srcpat, srctok = z[donor_perm], pat[donor_perm], toks[donor_perm]
        def hook(zz, hook):
            zz[:, :, H_] = srcz[:, :, H_]
            return zz
        hooks.append((f"blocks.{L_}.attn.hook_z", hook))
    lg, c2 = model.run_with_cache(toks, names_filter=lambda nm: nm == "ln_final.hook_scale") if not hooks else (None, None)
    if hooks:
        with model.hooks(fwd_hooks=hooks):
            lg, c2 = model.run_with_cache(toks, names_filter=lambda nm: nm == "ln_final.hook_scale")
    scale = c2["ln_final.hook_scale"][:, -1]
    o = srcz[:, -1, H_] @ model.W_O[L_, H_]
    direct = (o / scale) @ model.W_U[:, cls]
    return lg[:, -1][:, cls], direct, srcpat, srctok


def named(c, T, pat, tok):
    cls = ids[c]
    pos_cls = torch.full_like(tok, -1)
    for a, t in enumerate(cls.tolist()):
        pos_cls[tok == t] = a
    rows = torch.where((pos_cls >= 0).unsqueeze(-1), T[pos_cls.clamp_min(0)], torch.zeros(()))  # [B, T, n]
    return (pat.unsqueeze(-1) * rows).sum(1)


rng = torch.Generator().manual_seed(0)
res = {}
# fit one strength c per variant on the clean data (rows centred)
fitdata = {}
for (c, _), ps in groups.items():
    toks = model.to_tokens(ps)
    _, direct, pat, tok = run_group(c, toks)
    for k, T in tables(c).items():
        x = named(c, T, pat, tok); x = x - x.mean(-1, keepdim=True); y = direct - direct.mean(-1, keepdim=True)
        fitdata.setdefault(k, [0.0, 0.0]); fitdata[k][0] += (x * y).sum().item(); fitdata[k][1] += (x * x).sum().item()
strength = {k: max(v[0] / v[1], 0.0) if v[1] > 0 else 0.0 for k, v in fitdata.items()}
strength["none (direct effect removed)"] = 0.0
res["fitted_strength"] = {k: round(v, 3) for k, v in strength.items()}
for variant in tables("numbers"):
    tot = dict(g1=[0, 0], g2=[0, 0], g2_changed=[0, 0], g2_on_changed=[0, 0])
    for (c, _), ps in groups.items():
        toks = model.to_tokens(ps); B = len(ps)
        lg, direct, pat, tok = run_group(c, toks)
        repl = lg - direct + strength[variant] * named(c, tables(c)[variant], pat, tok)
        tot["g1"][0] += (repl.argmax(-1) == lg.argmax(-1)).sum().item(); tot["g1"][1] += B
        for _ in range(10):
            perm = torch.randperm(B, generator=rng)
            lgs, directs, pats, toks_d = run_group(c, toks, perm)
            repls = lgs - directs + strength[variant] * named(c, tables(c)[variant], pats, toks_d)
            tot["g2"][0] += (repls.argmax(-1) == lgs.argmax(-1)).sum().item(); tot["g2"][1] += B
            ch = lgs.argmax(-1) != lg.argmax(-1)
            tot["g2_changed"][0] += ch.sum().item(); tot["g2_changed"][1] += B
            tot["g2_on_changed"][0] += ((repls.argmax(-1) == lgs.argmax(-1)) & ch).sum().item(); tot["g2_on_changed"][1] += ch.sum().item()
    res[variant] = {k: round(v[0] / v[1], 4) for k, v in tot.items()}
    print(variant, res[variant], flush=True)
res["prompts"] = len(prompts)
json.dump(res, open(ROOT / "notes" / "primitives" / "results" / "P3d_succ_faithful.json", "w"), indent=1)
print(json.dumps(res, indent=1))
