"""E001: verify the TL->GPT2 conversion is exact, and measure SIIT model accuracy vs RASP ground truth.

usage: python scripts/verify_conversion.py [case_id ...]   (default: all categorical non-IOI cases downloaded)
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ibdecomp.adapter as ad  # noqa: E402  (patches from_pretrained / tasks)
import torch  # noqa: E402
from transformers import GPT2LMHeadModel  # noqa: E402

from ibdecomp.cases import HF_DIR, load_case, tl_forward  # noqa: E402
from ibdecomp.convert import convert  # noqa: E402

torch.set_grad_enabled(False)


def check(cid, n=512):
    c = load_case(cid)
    if not c.categorical:
        return dict(case=cid, skipped="numerical")
    path = convert(cid)
    model = GPT2LMHeadModel.from_pretrained(path).eval()
    sd, cfg = c.load_ll()
    tok = ad.patching_data.customTokenizer(json.load(open(path / "ib_meta.json"))["vocab_names"])
    ds = ad.IBDataset(tok, f"ib{cid}", seed=0)
    rng = random.Random(0)
    xs = [c.sample_input(rng) for _ in range(n)]
    items = [ds.make(x) for x in xs]
    inst = torch.tensor([i for i, _, _ in items])
    pos = torch.tensor([p for _, p, _ in items])
    lab = torch.tensor([l for _, _, l in items])
    g = model(input_ids=inst, position_ids=pos).logits  # [B, n+2, V]
    tl_toks = torch.tensor([[c.token_map.index("BOS")] + [c.token_map.index(v) for v in x] for x in xs])
    t = tl_forward(sd, cfg, tl_toks)  # [B, n+1, n_out]
    out_ids = torch.tensor(ds.meta["out_idx_to_id"])
    T = ds.meta["temperature"]
    t = t / T  # converted model's logits are temperature-scaled (argmax preserving)
    g_out = g[:, : t.shape[1], :][:, :, out_ids]
    maxdiff = (g_out - t)[:, 1:].abs().max().item()
    reldiff = maxdiff / t[:, 1:].abs().max().item()
    # argmax over full GPT2 vocab must equal TL argmax (non-output ids masked by constant)
    g_arg = g[:, 1: t.shape[1]].argmax(-1)
    t_arg = out_ids[t[:, 1:].argmax(-1)]
    agree = (g_arg == t_arg).float().mean().item()
    # accuracy vs RASP ground truth (positions with a defined label)
    target = lab[:, 2:]
    valid = target != tok.pad_token_id
    correct = (g_arg == target) | ~valid
    pos_acc = ((g_arg == target) & valid).sum().item() / max(valid.sum().item(), 1)
    seq_acc = correct.all(-1).float().mean().item()
    return dict(case=cid, model=path.name, causal=c.causal, maxdiff=round(maxdiff, 7), reldiff=float(f"{reldiff:.2e}"), argmax_agree=agree, T=round(T, 3),
                pos_acc_vs_rasp=round(pos_acc, 4), seq_acc_vs_rasp=round(seq_acc, 4),
                frac_undefined=round(1 - valid.float().mean().item(), 3), desc=c.description)


if __name__ == "__main__":
    ids = sys.argv[1:] or sorted([p.name for p in HF_DIR.iterdir() if (p / "ll_model.pth").exists() and not p.name.startswith("ioi")], key=int)
    res = []
    for cid in ids:
        try:
            r = check(cid)
        except Exception as e:  # noqa
            import traceback
            r = dict(case=cid, error=repr(e)[:300], tb=traceback.format_exc()[-800:])
        print(json.dumps(r), flush=True)
        res.append(r)
    out = Path(__file__).resolve().parents[1] / "runs" / "E001_conversion.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
