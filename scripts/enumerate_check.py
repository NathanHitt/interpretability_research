"""E007b: exhaustive behavioural check (G1) of a decompiled program on Huang et al.'s formal-language (BCE) models.

Enumerates EVERY input the model is trained/tested on: every string of the language with length in [min_len, max_len]
(default 1..50, the training range) at EVERY position offset in 0..(max_test_length - len) (default 150), laid out as the
decompiler's BCE dataset does: [BOS] s [EOS], pos_ids = offset .. offset+len+1. Runs the original model and the pruned
stage-3 program (PruningModelWithHooksForQK + oa_vecs) and compares with the decompiler's own BCE match rule: at every
position not holding EOS/PAD, the sign of every vocabulary logit must agree.

usage: python scripts/enumerate_check.py <exp dir> [--max_len 50] [--max_test_length 150] [--batch 4096]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ibdecomp.adapter as ad  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("exp")
ap.add_argument("--max_len", type=int, default=50)
ap.add_argument("--max_test_length", type=int, default=150)
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--stage", type=int, default=3)
a = ap.parse_args()
exp = Path(a.exp).resolve()
os.chdir(ad.PATCHING)
torch.set_grad_enabled(False)
torch.set_num_threads(int(os.environ.get("IB_THREADS", "4")))

from transformers import GPT2LMHeadModel  # noqa: E402
from patching_data import get_tokenizer_and_dataset_for_task  # noqa: E402
from patching_utils import restore_int_keys as convert_keys_to_int  # noqa: E402
from pruning_model import PruningModelWithHooks, PruningModelWithHooksForQK  # noqa: E402

cfg = yaml.safe_load(open(exp / "config.yaml"))
model_name = cfg["model_name"]
task = model_name.split("-")[0]
tok, ds = get_tokenizer_and_dataset_for_task(task, (0, 150), 150, {"period_for_data": 3})
lang = ds.language


def language_strings(max_len):
    """All strings of the language with 1 <= len <= max_len (generators per language; checked with belongs_to_lang)."""
    name = task.replace("bce_", "")
    out = []
    for n in range(1, max_len + 1):
        if name == "tomita1":
            cand = ["1" * n]
        elif name == "tomita2":
            cand = ["10" * (n // 2)] if n % 2 == 0 else []
        elif name == "aastar":
            cand = ["a" * n] if n % 2 == 0 else []
        elif name == "aaaastar":
            cand = ["a" * n] if n % 4 == 0 else []
        elif name == "ababstar":
            cand = ["ab" * (n // 2)] if n % 4 == 0 else []
        elif name == "tomita7":  # 0*1*0*1*
            cand = set()
            for i in range(n + 1):
                for j in range(n - i + 1):
                    for k in range(n - i - j + 1):
                        cand.add("0" * i + "1" * j + "0" * k + "1" * (n - i - j - k))
            cand = sorted(cand)
        else:
            raise NotImplementedError(name)
        for s in cand:
            try:
                ok = lang.belongs_to_lang(s)
            except Exception:
                ok = lang.belongs_to_lang(list(s))
            assert ok, (name, s)
            out.append(s)
    return out


strings = language_strings(a.max_len)
pairs = [(s, off) for s in strings for off in range(0, a.max_test_length - len(s) + 1)]
print(f"{model_name}: {len(strings)} strings (len 1..{a.max_len}), {len(pairs)} (string, offset) inputs", flush=True)

orig = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / model_name).eval()
model = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / model_name).eval()
out = json.load(open(exp / "output.json"))
pcfg = convert_keys_to_int(out[f"result_patching_config_global_iteration_{a.stage - 1}"])
oa = torch.load(exp / "oa_vecs.pt", map_location="cpu", weights_only=False)
oa.requires_grad_(False)
if a.stage == 3:
    hooked = PruningModelWithHooksForQK(model, pcfg, defaultdict(lambda: 0), hasattr(oa, "MLPs"), lambda *x, **k: None)
elif a.stage == 1:
    # stage-1 program (component-level graph); uses real or linearised LN as the run did
    hooked = PruningModelWithHooks(model, pcfg, defaultdict(lambda: 0), lambda *x, **k: None, cfg.get("linear_LN", True))
else:
    raise NotImplementedError("stage 2 check not implemented")
if a.stage == 3 and not any(pcfg[k] for k in pcfg if k == "lm_head") and all(
        not any(v for v in pcfg[l][t].values()) for l in pcfg if l != "lm_head" for t in ("k", "v", "qk")):
    print("WARNING: stage-3 config is empty; the decompiler skips testing for empty graphs and its stage-3 accuracy is "
          "copied from stage 1. Evaluate the stage-1 run instead (--stage 1).")

# group by sequence length so batches need no padding
by_len = defaultdict(list)
for s, off in pairs:
    by_len[len(s)].append((s, off))
n_tot = n_agree = 0
fails = []
for n in sorted(by_len):
    items = by_len[n]
    for i in range(0, len(items), a.batch):
        chunk = items[i:i + a.batch]
        ids = torch.tensor([[tok.bos_token_id] + [tok.vocab[ch] for ch in s] + [tok.eos_token_id] for s, _ in chunk])
        pos = torch.tensor([list(range(off, off + n + 2)) for _, off in chunk])
        lo = orig(input_ids=ids, position_ids=pos).logits
        lp = hooked(masks=torch.ones((1, 1)), oa_vecs=oa, input_ids=ids, position_ids=pos).logits
        mask = (ids == tok.pad_token_id) | (ids == tok.eos_token_id)
        agree = (((lo > 0) == (lp > 0)).all(-1) | mask).all(-1)
        n_tot += len(chunk)
        n_agree += agree.sum().item()
        for j in torch.nonzero(~agree).flatten().tolist()[:3]:
            if len(fails) < 20:
                fails.append(dict(string=chunk[j][0], offset=chunk[j][1]))
    print(f"  len {n:3d}: cumulative agreement {n_agree}/{n_tot} = {n_agree / n_tot:.6f}", flush=True) if n % 10 == 0 else None
res = dict(model=model_name, exp=exp.name, stage=a.stage, n_strings=len(strings), n_inputs=n_tot, n_agree=n_agree,
           agreement=n_agree / n_tot, example_failures=fails)
json.dump(res, open(exp / f"enumerate_check_stage{a.stage}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "example_failures"}), "\nexample failures:", fails[:5])
