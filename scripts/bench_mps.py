"""C1 (notes/compute/): CPU vs Apple GPU (MPS) for the three model sizes we use.

Times forward+backward (pruning-like) and forward-only (checking-like), averaged over 10 repetitions after 2 warm-up
steps. Caveat: the CPU is shared with other running jobs, so CPU timings are pessimistic; the load average is printed.
Results -> notes/compute/results/C1_mps_benchmark.json
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ibdecomp.adapter as ad  # noqa: E402
from transformers import GPT2LMHeadModel  # noqa: E402

torch.set_num_threads(4)


def bench(model, ids, pos, device, reps=10, backward=True):
    m = model.to(device)
    i, p = ids.to(device), pos.to(device)

    def step():
        out = m(input_ids=i, position_ids=p).logits
        if backward:
            out.float().pow(2).mean().backward()
        if device == "mps":
            torch.mps.synchronize()

    step(); step()
    t0 = time.perf_counter()
    for _ in range(reps):
        step()
    return (time.perf_counter() - t0) / reps


cases = []
m = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / ad.find_model_dir("ib24").name)
cases.append(("InterpBench case 24 (d40, 2 layers), batch 120 x 11", m, torch.randint(0, m.config.vocab_size, (120, 11)), torch.arange(11).repeat(120, 1)))
m = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / "bce_aaaastar-@2l1h64d4lr01drop")
cases.append(("paper bce_aaaastar (d64, 2 layers), batch 120 x 102", m, torch.randint(0, m.config.vocab_size, (120, 102)), torch.arange(102).repeat(120, 1)))
m = GPT2LMHeadModel.from_pretrained("gpt2")
cases.append(("GPT-2 small (d768, 12 layers), batch 256 x 9", m, torch.randint(0, m.config.vocab_size, (256, 9)), torch.arange(9).repeat(256, 1)))
print("load average at start:", os.getloadavg(), "| mps available:", torch.backends.mps.is_available(), flush=True)
res = []
for name, model, ids, pos in cases:
    for bw in (True, False):
        tc = bench(model, ids, pos, "cpu", backward=bw)
        tm = bench(model, ids, pos, "mps", backward=bw)
        row = dict(model=name, mode="fwd+bwd" if bw else "fwd", cpu_ms=round(tc * 1000, 1), mps_ms=round(tm * 1000, 1),
                   speedup=round(tc / tm, 2))
        res.append(row)
        print(f"{name:52s} {row['mode']:7s}  cpu {row['cpu_ms']:8.1f} ms  mps {row['mps_ms']:8.1f} ms  speedup {row['speedup']:5.2f}x", flush=True)
out = ROOT / "notes" / "compute" / "results" / "C1_mps_benchmark.json"
json.dump(dict(load_average=os.getloadavg(), results=res), open(out, "w"), indent=1)
print("saved", out)
