# Compute hypotheses (C-series)

## CH1 — The Apple GPU helps for large models but not for the tiny ones
Forward+backward on MPS is faster than CPU for GPT-2 small (d768) and the width-64/256 paper models with long
sequences, but not for InterpBench models (d<=60, length ~11), where per-operation overhead dominates.
**Status:** REVISED (C1, C1b): MPS is 2-7x faster on plain forward/backward passes at every size (C1), but 8.9x
SLOWER for a real decompiler pruning run on a small model (C1b: hook/sync overhead), and gives a different result.
Use MPS for big plain forward workloads only.

## CH2 — Oversubscription costs throughput
Running ~20 single/multi-threaded processes on 8 cores gives lower total throughput than a queue capped at ~7-8
concurrent single-thread jobs (context switching, cache thrashing, thread contention).
**Status:** open (C2).

## CH3 — Batching sparsity settings into one process multiplies throughput for tiny models
Running k pruning runs with different sparsity settings as one batched forward pass (one process) gives close to
k-fold throughput for tiny models, because a single run leaves most of the CPU idle per operation.
**Status:** open (C3; needs code changes in the pruning model).
