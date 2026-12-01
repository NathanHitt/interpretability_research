"""Turn a successful stage-3 pruning run into D-RASP code (decompiler steps 3, 5 and code generation).

usage: python scripts/postprocess.py <abs exp dir> [--skip_mlp] [--skip_prims] [--plots]
writes into the exp dir: converted_mlp.pt, attention_primitives/, drasp_code.txt, drasp_code_noprims.txt,
                         drasp_matrices.txt (rounded / non-primitive matrices in plain text)
"""
import json
import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ibdecomp.adapter as ad  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

torch.set_num_threads(1)
exp = Path(sys.argv[1]).resolve()
flags = set(sys.argv[2:])
os.chdir(ad.PATCHING)

# ---- step 1: MLP primitives (run_convert_mlp.py, unmodified, as __main__)
if "--skip_mlp" not in flags and not (exp / "converted_mlp.pt").exists():
    sys.argv = ["run_convert_mlp.py", "--exp_path", str(exp), "--skip_vis", "--do_test"]
    runpy.run_path(str(ad.PATCHING / "run_convert_mlp.py"), run_name="__main__")

# ---- step 2: attention / unembedding primitives
if "--skip_prims" not in flags and not (exp / "attention_primitives" / "configs").exists():
    import attention_primitives_hook
    import find_primitives_for_all_runs as fp
    import logits_primitives_hook

    if "--plots" not in flags:
        attention_primitives_hook.plot_and_save_primitives_matrices = lambda *a, **k: None
        logits_primitives_hook.plot_and_save_primitives_matrices = lambda *a, **k: None
    fp.PATH_TO_SAVED_MODELS = str(ad.SAVED_MODELS)
    if os.environ.get("PRIMS_SOFT") == "1":  # P2b: soft scales in the greedy search (branch new-primitives)
        fp.HYPERPARAMETERS_PRIMITIVES = [{"only_default_scalars": [False]}, {}]
    fp.run(fp.Args(exp_path=str(exp), device="cpu"))

# ---- step 3: code
from convert_to_code import convert_config_to_code_qk_pruned  # noqa: E402

cfg = json.load(open(exp / "output.json"))["result_patching_config_global_iteration_2"]
split = yaml.safe_load(open(exp / "config.yaml")).get("split_mlps", False)
conv = torch.load(exp / "converted_mlp.pt", map_location="cpu", weights_only=False) if (exp / "converted_mlp.pt").exists() else {}

code0, _ = convert_config_to_code_qk_pruned(json.loads(json.dumps(cfg)), split, conv)
(exp / "drasp_code_noprims.txt").write_text("\n".join(f"{i + 1}. {l}" for i, l in enumerate(code0)) + "\n")

pc = sorted((exp / "attention_primitives" / "configs").glob("*.json")) if (exp / "attention_primitives" / "configs").exists() else []
if pc:
    P = json.load(open(pc[0]))
    code, sel2cfg, var_map = convert_config_to_code_qk_pruned(json.loads(json.dumps(cfg)), split, conv, True, P["primitives"], return_var_mapping=True)
    (exp / "drasp_code.txt").write_text("\n".join(f"{i + 1}. {l}" for i, l in enumerate(code)) + "\n")
    # dump non-predefined (rounded) matrices as text so circled refs are readable without plots
    lines = [f"accuracy: {P.get('accuracy')}  acc_match: {P.get('acc_match')}"]
    tok = ad.patching_data.customTokenizer(ad.ib_meta(yaml.safe_load(open(exp / 'config.yaml'))['model_name'].split('-')[0])["vocab_names"])

    def walk(items, where):
        for it in items:
            lines.append(f"\n## {where}: q={it.get('activation_name_to_keep_q')} k={it.get('activation_name_to_keep_k', it.get('activation_name_to_keep'))}")
            lines.append(f"   primitive: {it.get('primitive')}")
            m = it.get("replacement_matrix")
            if m is not None:
                t = torch.tensor(m)
                lines.append(f"   matrix shape {tuple(t.shape)} nonzero {int((t != 0).sum())}")
                lines.append("   " + str(t.round(decimals=2).tolist()))

    for layer, heads in P["primitives"].items():
        if layer == "lm_head":
            walk(heads, "lm_head")
            continue
        for head, d in heads.items():
            walk(d.get("qk_interactions", []), f"L{layer}H{head} qk")
            walk(d.get("k_interactions", []), f"L{layer}H{head} k")
    lines.append("\nvocab: " + json.dumps(tok.vocab))
    (exp / "drasp_matrices.txt").write_text("\n".join(lines) + "\n")
print(open(exp / ("drasp_code.txt" if pc else "drasp_code_noprims.txt")).read())
