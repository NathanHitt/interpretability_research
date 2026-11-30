"""Unigram-baseline KL / match-accuracy for a converted model (delineate's get_baseline_loss_acc).
usage: python scripts/baseline.py <model_name> <out.json>"""
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ibdecomp.adapter as ad  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
sys.modules.setdefault("streamlit_app", types.ModuleType("streamlit_app"))
sys.modules["streamlit_app.my_paths"] = sys.modules["my_paths"]
import delineate_curve_for_model as dl  # noqa: E402

cfg = dict(model_name=sys.argv[1], device="cpu", seed=0, length_range=[0, 150], max_test_length=150,
           period_for_data=3, path_to_saved_model=str(ad.SAVED_MODELS))
kl, acc = dl.get_baseline_loss_acc(cfg)
json.dump({"kl": kl, "acc": acc}, open(sys.argv[2], "w"))
