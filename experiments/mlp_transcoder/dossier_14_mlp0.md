# Dossier: model 14, MLP0 (8 -> 32 -> 8) under interventions — Stage A (2026-12-06)
Data: `A_dossier_14_mlp0.json` (+ `.log`), `A4b_curve_14_mlp0.json`, `A4c_curve_in_program_14.json`.
Scripts: `a_dossier.py`, `a4b_curve.py`, `a4c_curve_in_program.py`. Ground truth = the network; 300 inputs per
intervention set (A1-A5), 1000 / 500 for the suite checks (A4b, A4c).

## A1 Input census
- Clean input is **one-dimensional**: 99.81% of its variance lies on one direction (next: 0.11%, 0.05%, 0.03%).
- 40 single interventions, 300 pairs, 200 sets of 3-8 (layer-0 atoms only; later layers cannot change MLP0's input).
- **Interventions stay on the clean line**: variance outside the clean direction <= 1.7% for every single; inputs
  stay inside the clean range along it (share outside <= 1.2%, one case 10%).
- "Off-range" therefore means **between clean points on the line**, not off the line. Distance to the nearest clean
  input, in units of the clean rms spread: in-range < 0.02 (22 singles), near 0.02-0.2 (15), off-range > 0.2 (3:
  gdelete L0H0 0.25, qk k L0H0 wte 0.16-0.22, value L0H3=2 0.21). Pairs: 80 / 174 / 46; sets 3+: 10 / 137 / 53.
- Only **L0H0** interventions move the input much. delete / gdelete L0H0 collapse every row to ONE point (1 on/off
  pattern); value L0H0 to 1-2; qk L0H0 to 2-3. L0H1-3 interventions leave the input in range (network answer unchanged).

## A2 Function census
- Clean inputs use **49 on/off patterns** (affine pieces) of the 32 neurons.
- Interventions create almost no new pieces: share of rows in a piece never used on clean inputs <= 3.4% (median 0);
  distance of the local affine map to the nearest clean map: 0 (median) in every set.
- So the MLP is never asked for genuinely new behaviour; it is evaluated at new POINTS of the same 1-D curve.

## A3 What downstream tolerates (perturbation size, in units of the clean output rms, at which 10% of answers flip)
- Clean output is also ~1-D: 99.82% / 0.18% / ~0.
- Random per-row noise: budget **0.046** on clean and most regimes; **0.013-0.018 under qk q L0H0 wpe / qk k L0H0 wte**
  (the fragile tests, 3x tighter); 0.14 under value L0H0 (looser); 0.05 under gdelete L0H0; 0.06-0.09 with L1H3 or
  MLP1 removed.
- By output direction (clean): the dominant direction tolerates 0.31; the other seven tolerate 0.03-0.11, i.e. the
  directions holding 0.2% of the variance are ~10x MORE sensitive. **Plain MSE weights errors the wrong way round.**

## A4 Where simple forms break (network with only MLP0 replaced; diagnostic)
| form | failing regimes (agreement) |
|---|---|
| table[pos, count] plain | gdelete L0H0 0.0; qk q L0H0 wpe 0.733; qk k L0H0 wte 0.527 |
| table + slope per row | gdelete L0H0 0.897 |
| table, count read interpolated from attention | same as plain |
| **curve: g(t), t = one scalar read from the MLP input** | **none: 115/115 singles, 405/405 pairs** (31 linear pieces) |
Why tables fail: they key on variables read from ATTENTION (the count), which a deletion of the head's output does
not change; the table then averages rows, but mean of outputs != output at the mean input on a kinked curve. The curve
reads its scalar from the MLP's actual input, so it follows every intervention.
**A4c, inside the minimal RASP program (M14, 21 entries):** exact MLP0: singles 114/114, pairs 397/405 (CP99 0.9575).
MLP0 = g(t): singles 113/114 (qk q L0H0 wpe 0.897, precision class, threshold 0.9), pairs 396/405 (CP99 0.9542).
One near-tie test short of the gate. t vs variables (program clean run): R2 0.785 with the integer count, 0.830 with
the continuous count read, 0.863 with continuous count + position (linear fits) -> t is count-like but its exact
meaning (probably the share of "a" among attended positions) is NOT pinned down yet.

## A5 Neuron roles
- No dead or always-on neuron; 12 of 32 neurons carry 90% of the output.
- Every top neuron has the **same profile**: (position, count) explains it exactly (R2 1.000), count alone 0.78-0.79;
  mean activation falls linearly with the count and reaches 0 at count 8. The hidden layer is one ramp feature copied
  across neurons with different gains and kink positions -> redundant, not sparse, in the neuron basis (matches M11-S:
  top-k neurons of the real MLP do worse than the linear baseline).

## What this means for Stage B
1. For this MLP the readable target is a **1-D piecewise-linear curve**, not a table and not a wide dictionary.
2. Read the latent input from the MLP's own input (a learned direction), not from upstream discrete variables.
3. Loss must weight output directions by downstream sensitivity (A3), not plain MSE.
4. Training data should cover the points BETWEEN clean inputs on the input line (cheap: sample along the line), which
   is what interventions produce; no intervention produced inputs off the line here.
5. Open: does "low-dimensional input + piecewise-linear curve" hold for MLPs that are not this simple (14 MLP1,
   103's MLPs, Tomita 7)? That is the first thing to check before B1.
