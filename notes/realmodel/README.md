# Sub-project: decompiling a known circuit in a real language model (started 2026-11-30; investigation I4)

Goal: extend the results beyond toy / semi-synthetic models by decompiling a well-documented circuit in a real LM
(induction in GPT-2 small) to D-RASP, and showing that interventions on the decompiled program predict interventions
on the real circuit. Uses our modified decompiler (selective LayerNorm) and any validated speedups (../speedups/).
Domain: a finite, exhaustively checkable task domain (repeated sequences over a small set of single-token words), so
the same exact checks as on InterpBench apply; claims hold on that domain only.
Files: hypotheses.md, experiment_log.md (R-series), results/.
