# Compute experiment log (C-series; append-only)

Machine: Apple Silicon Mac, 8 CPU cores, 16 GB RAM, PyTorch 2.6.0 with MPS backend.

## C1 — CPU vs Apple GPU (MPS) on plain forward/backward passes (2026-11-30 12:10)
`scripts/bench_mps.py` (10 reps after 2 warm-ups; HF GPT2LMHeadModel; 4 CPU threads). CPU shared with other jobs
(load average ~9 on 8 cores) → CPU timings pessimistic. Results: `results/C1_mps_benchmark.json`.
| model | fwd+bwd cpu → mps | fwd cpu → mps |
|---|---|---|
| InterpBench case 24 (d40, 2L), batch 120 x 11 | 49.1 → 22.5 ms (2.18x) | 15.8 → 8.8 ms (1.80x) |
| paper bce_aaaastar (d64, 2L), batch 120 x 102 | 241.7 → 72.3 ms (3.34x) | 214.2 → 31.2 ms (6.87x) |
| GPT-2 small (d768, 12L), batch 256 x 9 | 10,913 → 3,242 ms (3.37x) | 3,739 → 952 ms (3.93x) |
**Conclusion:** MPS faster at every size under current load; CH1 partly refuted (even tiny models gain ~2x, though
part of that is CPU contention). Plain passes exclude the decompiler's Python-hook overhead → next: C1b, time a real
pruning run on MPS vs CPU (needs a device option in our decompiler branch) and check results are unchanged.

## C1b — real pruning run on MPS vs CPU (2026-11-30)
Added `device: mps` to our decompiler branch (patching.py device selection). Same stage-1 job (ib24, coef 1e-3,
split_mlps False) on CPU (1 thread, as in our sweeps) then MPS, sequentially. Outputs: `runs/C1b/`.
| | CPU (1 thread) | MPS |
|---|---|---|
| wall-clock | 444 s | 3,959 s (8.9x SLOWER) |
| steps (50-step logs) | 3,250 (65) | 4,500 (90) |
| time per 50 steps | 6.8 s | 44 s |
| result | 12 edges, acc 1.000, heads L0H0+L0H3 | 4 edges, acc 1.000, head L0H0 |
**Conclusion:** for the decompiler's pruning on small models the GPU is ~6.5x slower per step: many tiny ops through
Python hooks plus host synchronisation (e.g. histograms on .cpu()) cost more than the faster arithmetic. Results also
DIFFER across devices (different RNG streams / floating point), so the device is part of the experimental setup
and must be fixed and recorded. CH1 revised: use MPS only for large plain forward passes (GPT-2 / R-experiments,
exhaustive enumeration checks with big batches), not for pruning small models.

## C2 — machine-wide job cap (prepared, 2026-11-30)
`src/ibdecomp/slots.py`: each pruning job (`scripts/run_patching.py`) takes one of N lock-file slots before starting;
enabled with env IB_MAX_JOBS=N, otherwise no-op. Planned test: 14 identical short stage-1 jobs, all at once vs capped
at 7, total wall-clock; best run when the machine is otherwise quiet (current background load confounds it).

## Adoption (2026-11-30)
Pruning stays on CPU (D8), MPS for large plain workloads (D9), device recorded (D10), job cap optional (D11).
Rationale: `../pipeline.md`.

## C3 — Apple GPU (MPS) vs CPU for pruning GPT-2 (planned 2026-11-30, before running)
C1b found MPS 8.9× slower than CPU for pruning a small InterpBench model (hook / synchronisation overhead). GPT-2 small
is about 1,000× larger, so the balance may flip. Same smoke job as R2 step 4 (stage 1, 32,936 edges, batch 32, 30
steps), `device: mps` vs `cpu`. Measure seconds per step; check that early losses agree.
CPU reference: about 100 s / step (R2 step 4, shared machine).
**C3 result (2026-11-30, rough).** Stage-1 pruning of the reduced GPT-2 (32,936 edges, batch 32): MPS ≈ 140 s per
training step (10 steps in ≈ 23 min) vs CPU ≈ 100 s per step (R2 smoke, 30 steps in ≈ 50 min).

Not a clean comparison: the R2 CPU smoke job was still in its (slow) evaluation phase and competed with the MPS run, and
there are no per-step timestamps in the logs. Both runs were stopped after training. The planned clean CPU run was not
started.

**Conclusion.** MPS gives no speed-up for this workload. The cost is the edge count, not arithmetic. ⇒ Restrict the
search first (path-relevance anchoring) and start with a shallow real model (attn-only-2l, R3). D8 stands: CPU for
pruning.
