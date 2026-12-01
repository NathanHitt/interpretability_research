"""P3b: do the NEW primitives (or_sink, succ, gt, suppress) describe GPT-2 small components better than the existing
ones (copy, plain patterns)? See notes/primitives/experiment_log.md (P3b)."""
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
L, H, D = model.cfg.n_layers, model.cfg.n_heads, model.cfg.d_model
res = {}
t0 = time.perf_counter()


def single(tokstr):
    t = model.to_tokens(tokstr, prepend_bos=False)[0]
    return t.item() if len(t) == 1 else None


def unit(X):
    X = X - X.mean(-1, keepdim=True)
    return X / X.norm(dim=-1, keepdim=True) * D ** 0.5


def r2(A, T):
    """R^2 of row-centred A explained by row-centred template T with one fitted scale"""
    A = A - A.mean(-1, keepdim=True); T = T - T.mean(-1, keepdim=True)
    a, t = A.flatten(), T.flatten()
    if t.norm() == 0:
        return 0.0
    c = max((a @ t) / (t @ t), torch.tensor(0.0))  # template sign is part of the primitive: no negative scaling
    return round(1 - ((a - c * t) ** 2).sum().item() / (a ** 2).sum().item(), 3), round(c.item(), 3)


def templates(n):
    i = torch.arange(n).view(n, 1); j = torch.arange(n).view(1, n)
    return {"copy": (i == j).float(), "suppress": -(i == j).float(), "succ": (j == i + 1).float(),
            "pred": (j == i - 1).float(), "gt": (j > i).float(), "lt": (j < i).float()}


# ---------------------------------------------------------------- Test 2a: successor templates on every head's OV
CLASSES = {
    "numbers": [f" {k}" for k in range(1, 21)],
    "weekdays": [" Monday", " Tuesday", " Wednesday", " Thursday", " Friday", " Saturday", " Sunday"],
    "months": [" January", " February", " March", " April", " May", " June", " July", " August", " September",
               " October", " November", " December"],
}
cls_ids = {c: [single(w) for w in ws] for c, ws in CLASSES.items()}
assert all(None not in v for v in cls_ids.values()), cls_ids
ov = {}
for c, ids in cls_ids.items():
    ids = torch.tensor(ids); n = len(ids)
    E = unit(model.W_E[ids]); WU = model.W_U[:, ids]; T = templates(n)
    for l in range(L):
        for h in range(H):
            A = unit(E @ model.W_V[l, h] @ model.W_O[l, h]) @ WU
            row = ov.setdefault(f"L{l}H{h}", {})
            row[c] = {k: r2(A, t)[0] for k, t in T.items()}
            row[c]["succ_argmax"] = round((A[:-1].argmax(-1) == torch.arange(1, n)).float().mean().item(), 2)
            row[c]["copy_argmax"] = round((A.argmax(-1) == torch.arange(n)).float().mean().item(), 2)
succ_rank = sorted(ov, key=lambda k: -sum(ov[k][c]["succ"] for c in CLASSES))
res["ov_top_succ_heads"] = {k: ov[k] for k in succ_rank[:6]}
res["ov_best_template_counts"] = {}
for k, row in ov.items():
    for c in CLASSES:
        best = max(templates(3), key=lambda t: row[c][t])
        res["ov_best_template_counts"].setdefault(c, {}).setdefault(best, 0)
        res["ov_best_template_counts"][c][best] += 1
print("2a OV done", round(time.perf_counter() - t0), "s; top succ heads", succ_rank[:6], flush=True)

# behaviour: counting-up prompts; does mean-ablating the top succ heads hurt the successor prediction?
prompts, answers = [], []
for c, ws in CLASSES.items():
    for k in range(len(ws) - 3):
        prompts.append("".join(ws[k:k + 3])); answers.append(cls_ids[c][k + 3])
toks = model.to_tokens(prompts)  # with BOS
lens = torch.tensor([len(model.to_tokens(p)[0]) for p in prompts])
ans = torch.tensor(answers)


def succ_acc(hooks=None):
    lg = model.run_with_hooks(toks, fwd_hooks=hooks or [])
    last = lg[torch.arange(len(prompts)), lens - 1]
    return round((last.argmax(-1) == ans).float().mean().item(), 3), round(last.log_softmax(-1)[torch.arange(len(ans)), ans].mean().item(), 3)


_, cache = model.run_with_cache(toks, names_filter=lambda nm: nm.endswith("hook_z"))
beh = {"model": succ_acc()}
for hd in succ_rank[:4] + ["L5H5", "L0H0"]:
    l, h = map(int, hd[1:].split("H"))
    mean_z = cache[f"blocks.{l}.attn.hook_z"][:, :, h].mean((0, 1))

    def hook(z, hook, h=h, m=mean_z):
        z[:, :, h] = m
        return z
    beh[f"ablate {hd}"] = succ_acc([(f"blocks.{l}.attn.hook_z", hook)])
res["succ_behaviour (accuracy, mean log-prob of successor)"] = beh
print("2a behaviour", beh, flush=True)

# ---------------------------------------------------------------- Test 2b: greater-than
yy = [y for y in range(2, 99) if single(f"{y:02d}") is not None
      and model.to_str_tokens(f" 17{y:02d}", prepend_bos=False) == [" 17", f"{y:02d}"]]
yy_ids = torch.tensor([single(f"{y:02d}") for y in yy])
prompts = [f"The war lasted from the year 17{y:02d} to the year 17" for y in yy]
toks = model.to_tokens(prompts)
assert len({len(model.to_tokens(q)[0]) for q in prompts}) == 1, "prompts must have equal token length"
logits, cache = model.run_with_cache(toks, names_filter=lambda nm: nm.endswith("mlp_out") or nm == "ln_final.hook_scale")
A_full = logits[:, -1][:, yy_ids]
T = templates(len(yy))
yv = torch.tensor(yy)
p = logits[:, -1].softmax(-1)[:, yy_ids]
gt_mass = (p * (yv.view(1, -1) > yv.view(-1, 1)).float()).sum(-1)
lt_mass = (p * (yv.view(1, -1) < yv.view(-1, 1)).float()).sum(-1)
scale = cache["ln_final.hook_scale"][:, -1]
mlp_dla = sum(cache[f"blocks.{l}.hook_mlp_out"][:, -1] for l in range(8, 12)) / scale @ model.W_U[:, yy_ids]
res["greater_than"] = dict(
    n_years=len(yy),
    full_model_R2={k: r2(A_full, t)[0] for k, t in T.items()},
    mlp8_11_direct_R2={k: r2(mlp_dla, t)[0] for k, t in T.items()},
    prob_mass_gt=round(gt_mass.mean().item(), 3), prob_mass_lt=round(lt_mass.mean().item(), 3),
    prob_diff=round((gt_mass - lt_mass).mean().item(), 3))
print("2b", res["greater_than"], flush=True)

# ---------------------------------------------------------------- Test 1: or_sink on induction heads
WORDS = [" cat", " dog", " house", " tree", " car", " book", " water", " river", " stone", " bird"]
wid = torch.tensor([single(w) for w in WORDS]); bos = model.tokenizer.bos_token_id
rng = random.Random(0)
IND = {"L5H5": 0.16, "L6H9": 0.16, "L7H10": 0.19, "L5H1": 0.6}  # measured BOS shares (P3, mean over periods)
sink = {}
for n in (3, 4, 5):
    allp = list(itertools.permutations(range(10), n))
    seqs = rng.sample(allp, min(1000, len(allp)))
    tk = torch.tensor([[bos] + [wid[i].item() for i in s] * 2 for s in seqs])
    second = list(range(n + 1, 2 * n)); B, Tn = tk.shape
    prev_tok = torch.cat([torch.full((B, 1), -1), tk[:, :-1]], 1)
    causal = torch.tril(torch.ones(Tn, Tn, dtype=torch.bool))
    ind = ((prev_tok.view(B, 1, Tn) == tk.view(B, Tn, 1)) & causal).float()
    bosm = torch.zeros(B, Tn, Tn); bosm[:, :, 0] = 1
    empty = ind.sum(-1, keepdim=True) == 0
    ind = torch.where(empty, bosm, ind / ind.sum(-1, keepdim=True).clamp_min(1))

    def run(rep):
        hooks = []
        for hd, w in rep.items():
            l, h = map(int, hd[1:].split("H"))
            pat = torch.where(empty, bosm, (1 - w) * ind + w * bosm)

            def hook(pattern, hook, h=h, pat=pat):
                pattern[:, h] = pat
                return pattern
            hooks.append((f"blocks.{l}.attn.hook_pattern", hook))
        return model.run_with_hooks(tk, fwd_hooks=hooks)[:, second][:, :, wid].argmax(-1)
    base = run({})
    for hd, wfit in IND.items():
        for w in (0.0, 0.1, 0.2, 0.3, wfit):
            key = f"{hd} w={'fit ' if w == wfit else ''}{w}"
            sink.setdefault(key, {})[f"n{n}"] = round((run({hd: w}) == base).all(-1).float().mean().item(), 4)
    for w in (0.0, "fit"):
        rep = {hd: (0.0 if w == 0.0 else wf) for hd, wf in IND.items()}
        sink.setdefault(f"all 4 heads w={w}", {})[f"n{n}"] = round((run(rep) == base).all(-1).float().mean().item(), 4)
    print("test1 n", n, round(time.perf_counter() - t0), "s", flush=True)
res["or_sink_agreement"] = sink
res["seconds"] = round(time.perf_counter() - t0, 1)
json.dump(res, open(ROOT / "notes" / "primitives" / "results" / "P3b_new_primitives.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "ov_top_succ_heads"}, indent=1))
print(json.dumps(res["ov_top_succ_heads"], indent=1))
