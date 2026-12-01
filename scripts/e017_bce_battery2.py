"""E017 v2 (exhaustive subsets, per-position, per-length, Clopper-Pearson bounds). E017: intervention battery for a decompiled program of a Huang et al. BCE (formal-language) model.
Network = the HF GPT-2 model; program = stage-3 PruningModelWithHooksForQK + oa_vecs (as enumerate_check.py).
Inputs: language strings grouped by (length, offset); donors drawn from the same group. BCE match rule: sign of every
logit at every non-EOS/PAD position. Interventions: single swaps of every head and MLP; all heads swapped together;
deletion (group mean) of each head and of all heads. usage: e017_bce_battery.py <exp dir> [--per_len 200] [--offsets 2]"""
import argparse, json, os, random, sys
from collections import defaultdict
from pathlib import Path
import torch, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ibdecomp.adapter as ad  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--per_len", type=int, default=200)
ap.add_argument("--offsets", type=int, default=2); ap.add_argument("--max_len", type=int, default=50)
a = ap.parse_args(); exp = Path(a.exp).resolve()
src = open(ROOT / "scripts" / "enumerate_check.py").read()
g = {"task": None}
os.chdir(ad.PATCHING); torch.set_grad_enabled(False); torch.set_num_threads(4)
from transformers import GPT2LMHeadModel  # noqa: E402
from patching_data import get_tokenizer_and_dataset_for_task  # noqa: E402
from patching_utils import restore_int_keys  # noqa: E402
from pruning_model import PruningModelWithHooksForQK  # noqa: E402
cfg = yaml.safe_load(open(exp / "config.yaml")); model_name = cfg["model_name"]; task = model_name.split("-")[0]
tok, ds = get_tokenizer_and_dataset_for_task(task, (0, 150), 150, {"period_for_data": 3}); lang = ds.language
exec(src[src.index("def language_strings"):src.index("strings = language_strings")], {**globals(), "task": task, "lang": lang}, g)
strings = g["language_strings"](a.max_len)
net = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / model_name).eval()
pm = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / model_name).eval()
pcfg = restore_int_keys(json.load(open(exp / "output.json"))["result_patching_config_global_iteration_2"])
oa = torch.load(exp / "oa_vecs.pt", map_location="cpu", weights_only=False); oa.requires_grad_(False)
hk = PruningModelWithHooksForQK(pm, pcfg, defaultdict(lambda: 0), hasattr(oa, "MLPs"), lambda *x, **k: None)
L, H = net.config.n_layer, net.config.n_head; hd = net.config.n_embd // H
prog_heads = {(l, int(h)) for l in range(L) for t in ("v", "qk", "k") for h, ps in pcfg[l][t].items() if ps}

# ---------------- program with activation patching (as e012 ProgramRunner)
state = dict(record=None, patch=None)
orig_af = hk.attention_forward


def af(module, layer=None):
    r = orig_af(module, layer=layer)
    acts = hk.activations
    if state["record"] is not None:
        for k, v in acts.items():
            if k.startswith(f"attn_output-{layer}-"):
                state["record"][k] = v.clone()
    for (pl, ph, vals) in (state["patch"] or []):
        if pl == layer:
            for k in list(acts):
                if k.startswith(f"attn_output-{pl}-{ph}-") and k in vals:
                    acts[k] = vals[k]
    return r


hk.attention_forward = af


def prog(ids, pos, record=False, patch=None):
    state["record"] = {} if record else None; state["patch"] = patch
    lo = hk(masks=torch.ones((1, 1)), oa_vecs=oa, input_ids=ids, position_ids=pos).logits
    rec = state["record"]; state["record"] = None; state["patch"] = None
    return lo, rec


# ---------------- network with head / MLP replacement
nstate = dict(record=None, replace={})


def mk_head_hook(l):
    def pre(mod, inp):
        x = inp[0]
        if nstate["record"] is not None:
            nstate["record"][("head", l)] = x.clone()
        for (kind, ll, h), val in nstate["replace"].items():
            if kind == "head" and ll == l:
                x = x.clone(); x[..., h * hd:(h + 1) * hd] = val[..., h * hd:(h + 1) * hd]
        return (x,)
    return pre


def mk_mlp_hook(l):
    def post(mod, inp, out):
        if nstate["record"] is not None:
            nstate["record"][("mlp", l)] = out.clone()
        for (kind, ll, _), val in nstate["replace"].items():
            if kind == "mlp" and ll == l:
                return val
        return out
    return post


for l in range(L):
    net.transformer.h[l].attn.c_proj.register_forward_pre_hook(mk_head_hook(l))
    net.transformer.h[l].mlp.register_forward_hook(mk_mlp_hook(l))


def netrun(ids, pos, record=False, replace=None):
    nstate["record"] = {} if record else None; nstate["replace"] = replace or {}
    lo = net(input_ids=ids, position_ids=pos).logits
    rec = nstate["record"]; nstate["record"] = None; nstate["replace"] = {}
    return lo, rec


def agree(lo1, lo2, ids):
    mask = (ids == tok.pad_token_id) | (ids == tok.eos_token_id)
    return (((lo1 > 0) == (lo2 > 0)).all(-1) | mask).all(-1)


# ---------------- groups
rng = random.Random(0)
by_len = defaultdict(list)
for s in strings:
    by_len[len(s)].append(s)
groups = []
for n, ss in sorted(by_len.items()):
    ss = rng.sample(ss, min(a.per_len, len(ss)))
    if len(ss) < 2:
        continue
    for _ in range(a.offsets):
        off = rng.randint(0, 150 - n)
        ids = torch.tensor([[tok.bos_token_id] + [tok.vocab[ch] for ch in s] + [tok.eos_token_id] for s in ss])
        pos = torch.tensor([list(range(off, off + n + 2))] * len(ss))
        groups.append((ids, pos))
heads = [(l, h) for l in range(L) for h in range(H)]
import itertools
from scipy.stats import beta as betad
comps_all = [("head", l, h) for l, h in heads] + [("mlp", l, 0) for l in range(L)]
interventions = []
for k in range(1, len(comps_all) + 1):
    for sub in itertools.combinations(comps_all, k):
        interventions.append(("swap", list(sub)))
        interventions.append(("delete", list(sub)))
tot = defaultdict(lambda: [0, 0, 0])
by_len = defaultdict(lambda: [0, 0])              # single-head swaps, by string length
pos_tot = defaultdict(lambda: [0, 0])             # per-position single-head swaps
base_agree = [0, 0]
gt = torch.Generator().manual_seed(1)
cname = lambda k: f"{k[0]}{k[1]}" + (f"H{k[2]}" if k[0] == "head" else "")
for ids, pos in groups:
    n = ids.shape[1] - 2
    nb, nrec = netrun(ids, pos, record=True); pb, prec = prog(ids, pos, record=True)
    ag = agree(nb, pb, ids); base_agree[0] += ag.sum().item(); base_agree[1] += len(ag)
    for mode, comps in interventions:
        name = f"{mode} " + "+".join(cname(k) for k in comps)
        perm = torch.randperm(len(ids), generator=gt)
        repl, ppatch = {}, []
        for kind, l, h in comps:
            src_ = nrec[(kind, l)]
            repl[(kind, l, h)] = src_[perm] if mode == "swap" else src_.mean(0, keepdim=True).expand_as(src_)
            if kind == "head" and (l, h) in prog_heads:
                vals = {k: (v[perm] if mode == "swap" else v.mean(0, keepdim=True).expand_as(v))
                        for k, v in prec.items() if k.startswith(f"attn_output-{l}-{h}-")}
                ppatch.append((l, h, vals))
        n_lo, _ = netrun(ids, pos, replace=repl)
        p_lo, _ = prog(ids, pos, patch=ppatch) if ppatch else (pb, None)
        a_ = agree(n_lo, p_lo, ids)
        t = tot[name]; t[0] += a_.sum().item(); t[1] += len(ids); t[2] += (~agree(n_lo, nb, ids)).sum().item()
        if mode == "swap" and len(comps) == 1 and comps[0][0] == "head":
            by_len[n][0] += a_.sum().item(); by_len[n][1] += len(ids)
    # per-position single-head swaps (one position at a time)
    for (l, h) in heads:
        perm = torch.randperm(len(ids), generator=gt)
        for q in range(ids.shape[1]):
            src_ = nrec[("head", l)].clone(); mixed = src_.clone(); mixed[:, q] = src_[perm][:, q]
            n_lo, _ = netrun(ids, pos, replace={("head", l, h): mixed})
            if (l, h) in prog_heads:
                vals = {}
                for k, v in prec.items():
                    if k.startswith(f"attn_output-{l}-{h}-"):
                        m_ = v.clone(); m_[:, q] = v[perm][:, q]; vals[k] = m_
                p_lo, _ = prog(ids, pos, patch=[(l, h, vals)])
            else:
                p_lo = pb
            a_ = agree(n_lo, p_lo, ids); pos_tot[f"L{l}H{h}"][0] += a_.sum().item(); pos_tot[f"L{l}H{h}"][1] += len(ids)
cp = lambda k_, n_: round(float(betad.ppf(0.01, k_, n_ - k_ + 1)), 4) if k_ > 0 else 0.0
res = dict(model=model_name, exp=exp.name, program_heads=sorted(f"L{l}H{h}" for l, h in prog_heads), inputs=sum(len(i) for i, _ in groups),
           groups=len(groups), clean_agreement=round(base_agree[0] / base_agree[1], 4),
           interventions={k: dict(agreement=round(v[0] / v[1], 4), lower99=cp(v[0], v[1]), network_change=round(v[2] / v[1], 4)) for k, v in tot.items()},
           single_head_swap_by_length={n_: round(v[0] / v[1], 4) for n_, v in sorted(by_len.items())},
           per_position_swaps={k: dict(agreement=round(v[0] / v[1], 4), lower99=cp(v[0], v[1])) for k, v in pos_tot.items()})
out = ROOT / "runs" / "E017"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / f"battery2_{model_name.split('-')[0]}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
