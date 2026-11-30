#!/bin/bash
# run one S3 config with our decompiler (selective-ln branch)
cfg="$1"; d=$(dirname "$cfg")
cd /Users/nathanhittesdorf/Desktop/interpretability_research
IB_DECOMPILER=ours IB_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/run_patching.py "$cfg" > "$d/stdout.txt" 2>&1
echo "done $cfg rc=$?"
