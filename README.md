# Decompiling InterpBench SIIT transformers to RASP

Applying the causal-pruning RASP decompiler of Huang et al. (2026, "Discovering Interpretable Algorithms by
Decompiling Transformers to RASP") to the semi-synthetic, ground-truth-circuit transformers of InterpBench
(Gupta et al., NeurIPS 2024). Question: which SIIT models compile back to short, readable D-RASP, and does the
recovered program match the Tracr circuit they were trained to implement?

## Layout
- `notes/` — `references.md` (papers, links), `hypotheses.md`, `investigations.md`, `experiment_log.md`
  (append-only), `reviewer_questions.md`, **`pipeline.md` (current pipeline decisions + rationale)**, `code_maps/`;
  sub-projects: `speedups/` (S-series), `compute/` (C-series), `realmodel/` (R-series), `lit_speedups/`.
- `external/` — cloned `decompiling_transformers` (unmodified) and `InterpBench`; `external/hf/` InterpBench weights.
  Converted models are written into `external/decompiling_transformers/share/saved_models/ib<case>[variant]-*`
  (several decompiler scripts hard-code that location).
- `src/ibdecomp/`
  - `cases.py` — load InterpBench cases (RASP program, token/output maps, sampler, weights) without iit/acdc.
  - `convert.py` — exact TL→GPT-2 conversion (zero-mean residual + constant direction, bias folding, head padding,
    shared vocab, temperature scaling, next-token shift layout).
  - `adapter.py` — runtime patches so the unmodified decompiler runs on converted models (`import` it first).
  - `delineate_local.py` — local port of the decompiler's sparsity-coefficient search (no HTCondor).
  - `groundtruth.py` — InterpBench ground-truth circuit nodes; comparison with pruned configs.
  - `relevance.py` — fast exact head-level single-swap relevance with tolerance δ (pipeline decisions D1-D4).
  - `slots.py` — optional machine-wide cap on concurrent pruning jobs (IB_MAX_JOBS).
- `scripts/`
  - `verify_conversion.py` — E001 exactness check.
  - `run_patching.py <config.yaml>` — one pruning job.
  - `delineate.py <exp_id> <case>...` — full stage 1→3 search for several models on a local worker pool.
  - `postprocess.py <exp dir>` — MLP/attention/unembedding primitives + D-RASP code.
  - `collect.py <exp_id>` — post-process chosen runs, compare with ground truth, write `runs/<exp_id>/report.md`.
- `runs/` — experiment outputs.

## Environment
`uv` venv at `.venv` (always invoke `.venv/bin/python`; `python` is aliased to the system interpreter here).
