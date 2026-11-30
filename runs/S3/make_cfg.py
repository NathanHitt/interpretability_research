"""Write an S3 stage-1 config (target-sparsity schedule) for a converted model. usage: make_cfg.py <task> <exp_name> <end_frac> [total] [ramp] [K] [test_steps] [seed]"""
import sys, yaml
sys.path.insert(0, "/Users/nathanhittesdorf/Desktop/interpretability_research/src")
from ibdecomp import adapter
from ibdecomp.delineate_local import BASE
task, name, end_frac = sys.argv[1], sys.argv[2], float(sys.argv[3])
total = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
ramp = int(sys.argv[5]) if len(sys.argv) > 5 else int(0.8 * total)
K = int(sys.argv[6]) if len(sys.argv) > 6 else 10
test_steps = int(sys.argv[7]) if len(sys.argv) > 7 else 100
seed = int(sys.argv[8]) if len(sys.argv) > 8 else 0
model = adapter.find_model_dir(task).name
c = dict(BASE)
c.update(model_name=model, output_dir="/Users/nathanhittesdorf/Desktop/interpretability_research/runs/S3", exp_name=name,
         split_mlps=False, linear_LN=False, lr_LN_var_for_pruning=0.0, baseline_loss=1.0, start_stage=1, end_stage=1, seed=seed,
         sparsity_coef0_for_pruning=0.0, sparsity_coef1_for_pruning=0, sparsity_coef2_for_pruning=0,
         target_schedule=dict(start_frac=1.0, end_frac=end_frac, ramp_steps=ramp, total_steps=total, lambda_lr=1e-3,
                              checkpoints=K, test_steps=test_steps))
import os; os.makedirs(f"{c['output_dir']}/{name}", exist_ok=True)
yaml.dump(c, open(f"{c['output_dir']}/{name}/config.yaml", "w"))
print(f"{c['output_dir']}/{name}/config.yaml", model)
