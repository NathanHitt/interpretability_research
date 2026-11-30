# Real-model hypotheses (R-series)

## RH1 — The induction circuit in GPT-2 small is identifiable on a small finite domain
On repeated sequences over ~10 single-token words, a previous-token head and induction heads (commonly reported:
L4H11; L5H1, L5H5, L6H9, L7H2, L7H10) carry the task; head ablations confirm them.
**Status:** open (R1).

## RH2 — GPT-2's induction heads are redundant (natural instance of Result 2)
Removing any single induction head leaves the task largely intact; removing several breaks it (OR-like structure).
If so, the original decompiler is expected to report fewer induction heads than the model uses.
**Status:** open (R1 redundancy scan; decompilation later).

## RH3 — Decompiled program predicts interventions on the real circuit
Head ablations / swaps applied to the decompiled program and to GPT-2 give the same answers on >= 90% of domain
inputs (G2/G3 agreement), for the program from our decompiler.
**Status:** open (later R-experiments).
