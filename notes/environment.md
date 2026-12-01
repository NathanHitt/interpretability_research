# Environment and third-party versions

- Decompiler (Huang et al. 2026): https://github.com/lacoco-lab/decompiling_transformers @ 787398b
  (local clone `external/decompiling_transformers`, tagged `huang2026-original`; never modified — reference copy).
  Our modified copy: git worktree `external/decompiling_transformers_ours` on branch `selective-ln` (from 787398b).
  Select with env var `IB_DECOMPILER=ours` (default `original`), see `src/ibdecomp/adapter.py`.
- InterpBench (Gupta et al. 2024): https://github.com/FlyingPumba/InterpBench @ 220791e (`external/InterpBench`).
- InterpBench weights: HF `cybershiptrooper/InterpBench` → `external/hf/`; planted models in `external/hf/planted/`
  (regenerate with `scripts/plant.py`).
- Converted models are written into `external/decompiling_transformers/share/saved_models/ib*` (regenerate with
  `scripts/verify_conversion.py`).
- Python: `.venv` (uv), Python 3.12, torch 2.6.0, transformers 4.49.0, transformer-lens 2.15.4, datasets 2.21.0,
  numpy 1.26.4, tracr (FlyingPumba fork), jax 0.7.1, reportlab. Use `.venv/bin/python` (`python` is aliased to the
  system interpreter in this shell).

## Decompiler variants (2026-11-30)
`IB_DECOMPILER=original` (default, upstream, `external/decompiling_transformers`, branch main) · `ours`
(`external/decompiling_transformers_ours`, branch selective-ln: selective LayerNorm, MPS option, target schedule) ·
`prims` (`external/decompiling_transformers_prims`, branch new-primitives = selective-ln + extended primitive library).
