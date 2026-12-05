"""Path-aware decompiler v1, end to end (first milestone: S1 relevance -> S2 structure -> stage-3 fit -> quick checks).
usage: IB_DECOMPILER=prims python scripts/decompile_v1.py <InterpBench model> [--steps 300]
Writes runs/V1/<model>/: structure.json (relevance summary, config, size), stage2_injected/, fit/ (decompiler stage 3),
quick_check.json (G1 + single-head swaps vs the network, program = fitted stage-3 path program)."""
import argparse, importlib.util, json, os, subprocess, sys, time
from pathlib import Path
import torch, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--delta", type=float, default=0.01)
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("i5", ROOT / "scripts" / "i5_head_consistency.py")
i5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(i5)
import ibdecomp.adapter as ad  # noqa: E402
from ibdecomp import construct  # noqa: E402
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("IB_THREADS", "4")))
t0 = time.perf_counter()
name = a.model
out = Path(os.environ["V1_OUT"]) if os.environ.get("V1_OUT") else ROOT / "runs" / "V1" / name
out.mkdir(parents=True, exist_ok=True)
c, sd, cfg, toks = i5.setup(name)
# ---- S1 + S2
_s1 = out / "s1_cache.json"
if os.environ.get("V1_STRUCTURE"):                              # a given structure (e.g. M2-folded): skip S1 / S2 / repair
    from ibdecomp.path_relevance import PathRelevance  # noqa: E402
    _st = json.load(open(os.environ["V1_STRUCTURE"]))
    res, info = {}, {k: v for k, v in _st.items() if k not in ("config", "size", "precheck_agreement")}
    R = PathRelevance(sd, cfg, toks, delta=a.delta, const_test=False)
    print("structure given:", os.environ["V1_STRUCTURE"], flush=True)
elif _s1.exists() and os.environ.get("V1_REUSE_S1") == "1":      # reuse S1 (relevance) when only S2+ changed
    from ibdecomp.path_relevance import PathRelevance  # noqa: E402
    _c = json.load(open(_s1)); res, info = _c["res"], _c["info"]
    R = PathRelevance(sd, cfg, toks, delta=a.delta)
    print("S1 reused from", _s1, flush=True)
else:
    R, res, info = construct.relevance(sd, cfg, toks, delta=a.delta)
    json.dump(dict(res=res, info=info), open(_s1, "w"), default=str)
if os.environ.get("V1_STRUCTURE"):
    pcfg = {(int(k) if k != "lm_head" else k): (list(v) if k == "lm_head" else
            {kk: ({int(h): list(p_) for h, p_ in vv.items()} if isinstance(vv, dict) else list(vv)) for kk, vv in v.items()})
            for k, v in _st["config"].items()}
else:
    pcfg = construct.build_stage2_config(R, res)
    info["completion"] = pcfg.pop("_completion_log", [])
info.update(size=construct.config_size(pcfg), seconds_relevance=round(time.perf_counter() - t0, 1))
# ---- pre-check gate (V1b): the structure on the exact network, everything outside it replaced by a position-independent
# constant (what the decompiler's stand-ins are). Seconds, vs minutes for stage 3. Below GATE -> stop before stage 3.
from ibdecomp.restricted import Restricted  # noqa: E402
GATE = float(os.environ.get("V1_GATE", "0.9"))
if os.environ.get("V1_REPAIR", "1") == "1" and not os.environ.get("V1_STRUCTURE"):          # program-level completeness (greedy on the pre-check itself)
    _t = time.perf_counter(); info["repair"] = []
    construct.repair_precheck(R, res, pcfg, gate=GATE + 0.01, log=info["repair"])
    info.update(size=construct.config_size(pcfg), seconds_repair=round(time.perf_counter() - _t, 1))
_n = min(R.N, 3000)
_Rr = Restricted(R, pcfg, global_means=True)
_pr, _ = _Rr.forward(R.toks[:_n])
info["precheck_agreement"] = round((_pr == R.base[:_n]).float().mean().item(), 4)
json.dump(dict(info, config={str(k): v for k, v in pcfg.items()}), open(out / "structure.json", "w"), indent=1, default=str)
print("structure:", json.dumps({k: v for k, v in info.items()}), flush=True)
if info["precheck_agreement"] < GATE and os.environ.get("V1_FORCE") != "1":
    print(f"PRE-CHECK FAILED: structure agrees {info['precheck_agreement']} < {GATE} with constant stand-ins; stage 3 skipped", flush=True)
    sys.exit(3)
# ---- injection + stage-3 fit with the decompiler
exp_id, prefix = i5.ORIG_RUNS[name]
d = next((ROOT / "runs" / exp_id).glob(prefix + "*"))
base = yaml.safe_load(open(d / json.load(open(d / "summary.json"))["chosen"][3] / "config.yaml"))
os.chdir(ad.PATCHING)
from transformers import GPT2LMHeadModel  # noqa: E402
model = GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / base["model_name"]).eval()
_meta = json.load(open(ad.SAVED_MODELS / base["model_name"] / "ib_meta.json"))
_tk = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(3))[:2000]]
_ids = torch.cat([torch.tensor(_meta["tl_in_to_id"])[_tk], torch.full((_tk.shape[0], 1), _meta["specials"]["eos"])], 1)
_pos = torch.cat([torch.arange(_tk.shape[1]), torch.tensor([_meta["n_ctx"]])]).repeat(_tk.shape[0], 1)
inj = construct.make_stage3_input(model, pcfg, out / "stage2_injected", init_data=(_ids, _pos))   # analytic stand-ins
y = construct.stage3_yaml(base, inj, out, "fit", steps=a.steps)
(out / "fit").mkdir(exist_ok=True)
yaml.safe_dump(y, open(out / "fit" / "config.yaml", "w"))
env = dict(os.environ, IB_DECOMPILER=os.environ.get("IB_DECOMPILER", "prims"), IB_THREADS=os.environ.get("IB_THREADS", "4"),
           IB_PRETRAIN_STEPS=os.environ.get("IB_PRETRAIN_STEPS", "200"), IB_TEST_STEPS=os.environ.get("IB_TEST_STEPS", "25"),
           IB_QBIAS_INIT=str(out / "stage2_injected" / "q_bias_init.pt"))
r = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "scripts" / "run_patching.py"), str(out / "fit" / "config.yaml")],
                   cwd=str(ROOT), env=env, capture_output=True, text=True)
open(out / "fit" / "stdout_v1.txt", "w").write(r.stdout[-20000:] + "\n" + r.stderr[-20000:])
if r.returncode != 0:
    print("stage-3 fit FAILED; see", out / "fit" / "stdout_v1.txt"); print(r.stderr[-3000:]); sys.exit(1)
fo = json.load(open(out / "fit" / "output.json"))
final_cfg = fo["result_patching_config_global_iteration_2"]
print("fit:", {k: fo[k] for k in ("acc_match", "kl_div") if k in fo}, flush=True)

if os.environ.get("V1_QUICK") != "1":           # redundant with S3' (v1_interv_fit LPG); opt-in only
    json.dump(dict(model=name, fit={k: fo[k] for k in ("acc_match", "kl_div") if k in fo}, size_paths=info["size"],
                   precheck=info["precheck_agreement"], seconds=round(time.perf_counter() - t0, 1)), open(out / "quick_check.json", "w"), indent=1)
    sys.exit(0)
# ---- quick checks: G1 and single-head swaps (program = fitted stage-3 path program), as E012
spec2 = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec2); sys.argv = sys.argv[:1]; spec2.loader.exec_module(lb)
from patching_utils import restore_int_keys  # noqa: E402
from pruning_model import PruningModelWithHooksForQK  # noqa: E402
from collections import defaultdict  # noqa: E402
oa = torch.load(out / "fit" / "oa_vecs.pt", map_location="cpu", weights_only=False); oa.requires_grad_(False)
hk = PruningModelWithHooksForQK(GPT2LMHeadModel.from_pretrained(ad.SAVED_MODELS / base["model_name"]).eval(),
                                restore_int_keys(final_cfg), defaultdict(lambda: 0), hasattr(oa, "MLPs"), lambda *x, **k: None)
meta = json.load(open(ad.SAVED_MODELS / base["model_name"] / "ib_meta.json"))
P = lb.ProgramRunner(hk, oa, meta)
M = lb.TLForward(sd, cfg); N = toks.shape[0]
allh = sorted((l, h) for l in range(M.L) for h in range(M.H))
clean = i5.clean_head_outputs(M, toks); mean_out = [o_.mean(0, keepdim=True) for o_ in clean]
net_clean = i5.answers(M, toks, set(allh), mean_out)
prog_clean = torch.cat([P.answers(toks[i:i + 2048])[0] for i in range(0, N, 2048)])
used = lb.program_heads(restore_int_keys(final_cfg))
g = torch.Generator().manual_seed(1); perms = [torch.randperm(N, generator=g) for _ in range(2)]
per = {}
for (l, h) in allh:
    ag = []
    for p in perms:
        net = i5.answers(M, toks, set(allh), mean_out, (l, h, "swap", p, clean))
        if (l, h) in used:
            outs = []
            for i in range(0, N, 2048):
                idx = torch.arange(i, min(i + 2048, N))
                _, donor = P.answers(toks[p[idx]], record=True)
                outs.append(P.answers(toks[idx], patch=(l, h, donor))[0])
            pr = torch.cat(outs)
        else:
            pr = prog_clean
        ag.append((pr == net).all(-1).float().mean().item())
    per[f"L{l}H{h}"] = round(sum(ag) / 2, 4)
qc = dict(model=name, clean_agreement=round((prog_clean == net_clean).all(-1).float().mean().item(), 4),
          single_head_swaps=per, swap_mean=round(sum(per.values()) / len(per), 4), swap_worst=min(per.values()),
          program_heads=sorted(f"L{l}H{h}" for l, h in used), size_paths=info["size"], seconds=round(time.perf_counter() - t0, 1))
json.dump(qc, open(out / "quick_check.json", "w"), indent=1)
print("quick check:", json.dumps(qc), flush=True)
