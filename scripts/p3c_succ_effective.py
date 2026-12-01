"""P3c: successor primitive re-test with EFFECTIVE embeddings (W_E + MLP0(LN(W_E)), Gould et al. 2023) for GPT-2 small.
OV of every head on numbers / weekdays / months: template fits (positive scale) and argmax shares; the reported successor
head L9H1 listed explicitly; behaviour: joint mean-ablation of the top succ heads on short counting prompts."""
import json
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
torch.set_grad_enabled(False); torch.set_num_threads(4)
from transformer_lens import HookedTransformer  # noqa: E402
model = HookedTransformer.from_pretrained("gpt2", device="cpu"); model.eval()
L, H, D = model.cfg.n_layers, model.cfg.n_heads, model.cfg.d_model
single = lambda s: (lambda t: t.item() if len(t) == 1 else None)(model.to_tokens(s, prepend_bos=False)[0])
CLASSES = {"numbers": [f" {k}" for k in range(1, 21)],
           "weekdays": [" Monday", " Tuesday", " Wednesday", " Thursday", " Friday", " Saturday", " Sunday"],
           "months": [" January", " February", " March", " April", " May", " June", " July", " August", " September",
                      " October", " November", " December"]}
ids = {c: torch.tensor([single(w) for w in ws]) for c, ws in CLASSES.items()}


def unit(X):
    X = X - X.mean(-1, keepdim=True)
    return X / X.norm(dim=-1, keepdim=True) * D ** 0.5


def eff(t):  # effective embedding: token embedding + MLP0 applied to it (attention of layer 0 ignored, as in Gould et al.)
    e = model.W_E[t]
    return e + model.blocks[0].mlp(model.blocks[0].ln2(e.unsqueeze(0)))[0]


def templates(n):
    i = torch.arange(n).view(n, 1); j = torch.arange(n).view(1, n)
    return {"copy": (i == j).float(), "suppress": -(i == j).float(), "succ": (j == i + 1).float(),
            "pred": (j == i - 1).float(), "gt": (j > i).float(), "lt": (j < i).float()}


def r2(A, T):
    A = A - A.mean(-1, keepdim=True); T = T - T.mean(-1, keepdim=True)
    a, t = A.flatten(), T.flatten()
    c = max((a @ t) / (t @ t), torch.tensor(0.0))
    return round(1 - ((a - c * t) ** 2).sum().item() / (a ** 2).sum().item(), 3)


ov = {}
for c, t in ids.items():
    E = unit(eff(t)); WU = model.W_U[:, t]; n = len(t); T = templates(n)
    for l in range(L):
        for h in range(H):
            A = unit(E @ model.W_V[l, h] @ model.W_O[l, h]) @ WU
            row = ov.setdefault(f"L{l}H{h}", {})
            row[c] = {k: r2(A, tt) for k, tt in T.items()}
            row[c]["succ_argmax"] = round((A[:-1].argmax(-1) == torch.arange(1, n)).float().mean().item(), 2)
            row[c]["copy_argmax"] = round((A.argmax(-1) == torch.arange(n)).float().mean().item(), 2)
rank = sorted(ov, key=lambda k: -sum(ov[k][c]["succ_argmax"] for c in CLASSES))
best_counts = {}
for k, row in ov.items():
    for c in CLASSES:
        b = max(templates(3), key=lambda tt: row[c][tt]); best_counts.setdefault(c, {}).setdefault(b, 0); best_counts[c][b] += 1
res = dict(embedding="effective (W_E + MLP0)", top_by_succ_argmax={k: ov[k] for k in rank[:8]}, L9H1=ov["L9H1"],
           best_template_counts=best_counts)
print("top succ heads (argmax):", [(k, {c: ov[k][c]["succ_argmax"] for c in CLASSES}) for k in rank[:8]], flush=True)
print("L9H1:", ov["L9H1"], flush=True)

# behaviour: short counting prompts "x_k x_{k+1}" -> x_{k+2}; joint ablation of the top-3 succ heads (+ L9H1)
prompts, answers = [], []
for c, ws in CLASSES.items():
    for k in range(len(ws) - 2):
        prompts.append("".join(ws[k:k + 2])); answers.append(ids[c][k + 2].item())
toks = model.to_tokens(prompts); lens = torch.tensor([len(model.to_tokens(p)[0]) for p in prompts]); ans = torch.tensor(answers)
_, cache = model.run_with_cache(toks, names_filter=lambda nm: nm.endswith("hook_z"))


def score(heads):
    hooks = []
    for hd in heads:
        l, h = map(int, hd[1:].split("H"))
        mz = cache[f"blocks.{l}.attn.hook_z"][:, :, h].mean((0, 1))
        hooks.append((f"blocks.{l}.attn.hook_z", lambda z, hook, h=h, mz=mz: z.index_copy_(2, torch.tensor([h]), mz.view(1, 1, 1, -1).expand(z.shape[0], z.shape[1], 1, -1)) if False else _set(z, h, mz)))
    lg = model.run_with_hooks(toks, fwd_hooks=hooks)
    last = lg[torch.arange(len(prompts)), lens - 1]
    return round((last.argmax(-1) == ans).float().mean().item(), 3), round(last.log_softmax(-1)[torch.arange(len(ans)), ans].mean().item(), 3)


def _set(z, h, mz):
    z[:, :, h] = mz
    return z


beh = {"model": score([]), "ablate L9H1": score(["L9H1"]), "ablate top-3 succ heads": score(rank[:3]),
       "ablate top-3 + L9H1": score(rank[:3] + ["L9H1"]), "ablate 3 random-ish heads (L2H5, L3H3, L8H8)": score(["L2H5", "L3H3", "L8H8"])}
res["behaviour (accuracy, mean log-prob of successor)"] = beh
print(json.dumps(beh), flush=True)
json.dump(res, open(ROOT / "notes" / "primitives" / "results" / "P3c_succ_effective.json", "w"), indent=1)
