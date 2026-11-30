# Sub-project: speeding up decompilation (started 2026-11-30)

**Purpose.** An attempt to make the decompilation-and-checking pipeline cheaper WITHOUT weakening its guarantees.
The main project (see ../) checks programs exhaustively (every input) and prunes with ~40 mask-learning runs per
model; this costs hours to days per model on a laptop. This sub-project tests speedups suggested by the literature
review in ../lit_speedups/ (pruning_search.md, patching_checks.md, verification.md).

Files: `hypotheses.md` (S-hypotheses), `experiment_log.md` (S-experiments, append-only), `results/` (JSON/figures).
Rule carried over from the main project: a speedup is acceptable only if exact verdicts are unchanged (checked against
the slow method), or if any loss is measured and reported.
