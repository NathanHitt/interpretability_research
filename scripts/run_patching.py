"""Run one decompiler pruning job (patching.py) on a converted InterpBench model, locally on CPU.

usage: python scripts/run_patching.py <config.yaml>
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ibdecomp.adapter  # noqa: E402,F401  (must precede decompiler imports)
import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("IB_THREADS", "1")))
import patching  # noqa: E402

if __name__ == "__main__":
    from ibdecomp.slots import job_slot  # machine-wide job cap (C2); no-op unless IB_MAX_JOBS is set

    cfg = Path(sys.argv[1]).resolve()
    os.chdir(ibdecomp.adapter.PATCHING)
    with job_slot():
        patching.run([f"--config_path={cfg}"], standalone_mode=False)
