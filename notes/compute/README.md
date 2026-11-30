# Sub-project: using this Mac's compute better (started 2026-11-30)

**Purpose.** Get more throughput from the local machine (8-core Apple CPU + Apple GPU via PyTorch MPS) before paying
for external compute. Complements ../speedups/ (which reduces the WORK needed); this sub-project reduces the
WALL-CLOCK for a given amount of work. External options (university cluster, rented GPUs, cloud agents) are deferred.

Experiments (C-series): C1 GPU (MPS) benchmark; C2 one job queue sized to the cores instead of oversubscription;
C3 batching several pruning runs (sparsity settings) into one process.
Files: hypotheses.md, experiment_log.md, results/. Rule: a change is adopted only if results are unchanged (same
programs / verdicts up to the stated tolerance) and the wall-clock gain is measured.
