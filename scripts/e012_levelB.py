"""E012 / I5 level B (v1): intervention consistency of the decompiler's ACTUAL program (path-level pruned graph with
its own learned constants, i.e. what the readable D-RASP code is written from), before primitive naming.

Program = stage-3 PruningModelWithHooksForQK(config, oa_vecs) of the chosen run, on the converted GPT-2 model.
Network = original InterpBench model (plain-torch TL forward; exact to 1e-5 vs the converted model, E001).
Intervention, for every network head h and donor permutation p:
  network: h's output := its output on the donor input;
  program: every program activation created by head h (names "attn_output-<l>-<h>-...") := the program's own value on
           the donor input (downstream program values are recomputed from it); if no program path passes through h the
           program predicts no change.
Agreement: share of inputs where program and network give the same answer at every position.
usage: python scripts/e012_levelB.py <model> [...]   (24 13 14 7 19n 103 2 24pa50 24pc50)
"""
import importlib.util
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ibdecomp.adapter as ad  # noqa: E402

spec = importlib.util.spec_from_file_location("i5", ROOT / "scripts" / "i5_head_consistency.py")
i5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(i5)
os.chdir(ad.PATCHING)
from patching_utils import restore_int_keys  # noqa: E402
from pruning_model import PruningModelWithHooksForQK  # noqa: E402
from transformers import GPT2LMHeadModel  # noqa: E402

from ibdecomp.relevance import TLForward  # noqa: E402

torch.set_grad_enabled(False)
torch.set_num_threads(3)
N_DONORS, CHUNK = 2, 2048


def load_program(name):
    exp_id, prefix = i5.ORIG_RUNS[name]
    d = next((ROOT / "runs" / exp_id).glob(prefix + "*"))
    chosen = json.load(open(d / "summary.json"))["chosen"][3]
    exp = d / chosen
    model_name = d.name
    if os.environ.get("PROGRAM_DIR"):  # an explicit run dir (e.g. runs/V1/<model>/fit from the v1 decompiler)
        exp = Path(os.environ["PROGRAM_DIR"]); exp_id = "V1"; chosen = exp.name
        cfg = restore_int_keys(json.load(open(exp / "output.json"))["result_patching_config_global_iteration_2"])
        oa = torch.load(exp / "oa_vecs.pt", map_location="cpu", weights_only=False); oa.requires_grad_(False)
        model = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / model_name).eval()
        hooked = PruningModelWithHooksForQK(model, cfg, defaultdict(lambda: 0), hasattr(oa, "MLPs"), lambda *a, **k: None)
        meta = json.load(open(ad.SAVED_MODELS / model_name / "ib_meta.json"))
        return hooked, oa, meta, str(exp.relative_to(ROOT / "runs"))
    if os.environ.get("PROGRAM_ROOT"):  # e.g. P4b: same chosen run, re-post-processed with another primitive library
        exp = ROOT / "runs" / os.environ["PROGRAM_ROOT"] / d.name / chosen
        exp_id = os.environ["PROGRAM_ROOT"]
    cfg = restore_int_keys(json.load(open(exp / "output.json"))["result_patching_config_global_iteration_2"])
    oa = torch.load(exp / "oa_vecs.pt", map_location="cpu", weights_only=False)
    oa.requires_grad_(False)
    model = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / model_name).eval()
    hooked = PruningModelWithHooksForQK(model, cfg, defaultdict(lambda: 0), hasattr(oa, "MLPs"), lambda *a, **k: None)
    meta = json.load(open(ad.SAVED_MODELS / model_name / "ib_meta.json"))
    return hooked, oa, meta, f"{exp_id}/{model_name}/{chosen}"


class ProgramRunner:
    """Runs the program; optionally overwrites activations of one head with recorded donor values."""

    def __init__(self, hooked, oa, meta):
        self.hk, self.oa, self.meta = hooked, oa, meta
        self.record, self.patch = None, None
        orig_af = hooked.attention_forward

        def af(module, layer=None):
            r = orig_af(module, layer=layer)
            acts = self.hk.activations
            if self.record is not None:
                for k, v in acts.items():
                    if k.startswith(f"attn_output-{layer}-"):
                        self.record[k] = v.clone()
            if self.patch is not None:  # (l, h, donor_acts) or a list of them; donor values may broadcast over batch
                for hl, hh, donor in (self.patch if isinstance(self.patch, list) else [self.patch]):
                    if layer == hl:
                        for k in list(acts):
                            if k.startswith(f"attn_output-{hl}-{hh}-") and k in donor:
                                acts[k] = donor[k].expand_as(acts[k])
            return r

        hooked.attention_forward = af
        self.out_ids = torch.tensor(meta["out_idx_to_id"])

    def layout(self, tl_toks):
        """TL token ids [B, n+1] (BOS first) -> converted ids/pos with trailing dummy, as in adapter.IBDataset."""
        tl2id = torch.tensor(self.meta["tl_in_to_id"])
        B, T = tl_toks.shape
        eos = self.meta["specials"]["eos"]
        ids = torch.cat([tl2id[tl_toks], torch.full((B, 1), eos)], 1)
        pos = torch.cat([torch.arange(T), torch.tensor([self.meta["n_ctx"]])]).repeat(B, 1)
        return ids, pos

    def answers(self, tl_toks, record=False, patch=None):
        ids, pos = self.layout(tl_toks)
        self.record = {} if record else None
        self.patch = patch
        lg = self.hk(masks=torch.ones((1, 1)), oa_vecs=self.oa, input_ids=ids, position_ids=pos).logits
        rec, self.record, self.patch = self.record, None, None
        n = tl_toks.shape[1] - 1
        return lg[:, 1:n + 1][:, :, self.out_ids].argmax(-1), rec  # class indices, aligned with TL positions 1..n


def program_heads(cfg):
    heads = set()
    for k, v in cfg.items():
        if k == "lm_head":
            continue
        for t in ("v", "qk", "k"):
            for h, paths in v.get(t, {}).items():
                if paths:
                    heads.add((int(k), int(h)))
    return heads


def main(name):
    c, sd, cfg, toks = i5.setup(name)
    M = TLForward(sd, cfg)
    N = toks.shape[0]
    hooked, oa, meta, src = load_program(name)
    P = ProgramRunner(hooked, oa, meta)
    allh = sorted((l, h) for l in range(M.L) for h in range(M.H))
    clean = i5.clean_head_outputs(M, toks)
    mean_out = [o.mean(0, keepdim=True) for o in clean]
    net_clean = i5.answers(M, toks, set(allh), mean_out)
    g = torch.Generator().manual_seed(1)
    perms = [torch.randperm(N, generator=g) for _ in range(N_DONORS)]
    prog_clean = torch.cat([P.answers(toks[i:i + CHUNK])[0] for i in range(0, N, CHUNK)])
    # heads actually used by the program = heads with a kept v/qk/k path (from the stage-3 config)
    pcfg = restore_int_keys(json.load(open(ROOT / "runs" / src / "output.json"))["result_patching_config_global_iteration_2"])
    used = {(l, h) for (l, h) in program_heads(pcfg)}
    res = dict(model=name, task=c.description, inputs=N, donors=N_DONORS, program=src,
               program_heads=[f"L{l}H{h}" for l, h in sorted(used)],
               clean_agreement=round((prog_clean == net_clean).all(-1).float().mean().item(), 4), per_head={})
    for (l, h) in allh:
        agree, net_change = [], []
        for p in perms:
            net = i5.answers(M, toks, set(allh), mean_out, (l, h, "swap", p, clean))
            net_change.append((net != net_clean).any(-1).float().mean().item())
            if (l, h) in used:
                outs = []
                for i in range(0, N, CHUNK):
                    idx = torch.arange(i, min(i + CHUNK, N))
                    _, donor = P.answers(toks[p[idx]], record=True)
                    outs.append(P.answers(toks[idx], patch=(l, h, donor))[0])
                prog = torch.cat(outs)
            else:
                prog = prog_clean
            agree.append((prog == net).all(-1).float().mean().item())
        res["per_head"][f"L{l}H{h}"] = dict(agreement=round(sum(agree) / len(agree), 4),
                                            network_change=round(sum(net_change) / len(net_change), 4),
                                            in_program=(l, h) in used)
    vals = [v["agreement"] for v in res["per_head"].values()]
    res["swap_mean"], res["swap_worst"] = round(sum(vals) / len(vals), 4), min(vals)
    res["worst_head"] = min(res["per_head"], key=lambda k: res["per_head"][k]["agreement"])
    out = ROOT / "runs" / "E012"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"levelB_{name}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_head"}), flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        main(nm)
