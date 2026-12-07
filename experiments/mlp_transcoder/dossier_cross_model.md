# Stage A across models: seven MLPs (2026-12-07)

Sources: `A_dossier_<model>_mlp<l>.json` (dossier), `A4b_curve_<model>_mlp<l>.json` (low-direction curve),
`A4d_named_19n_mlp0.json` (naming the directions). All form tests are diagnostics in the network with only that MLP
replaced; ground truth is the network. Pass = every single test >= 0.9 and pairs CP99 >= 0.95.

## Summary table

| MLP | width in / hidden | clean input rank99 (participation ratio) | on/off patterns on clean | neurons for 90% of output | lowest passing number of input directions | simple table form |
|---|---|---|---|---|---|---|
| 14 MLP0 | 8 / 32 | 1 | 49 | 12 | **1**: 115/115, 405/405 | fails (reads count from attention) |
| 14 MLP1 | 8 / 32 | 2 (1.06) | 8 | 5 (17 dead) | **6**: 115/115, 405/405; 1-4 fail (CP99 0.84-0.86) | table[pos, count] + slope fails 1 test (0.69) |
| 19n MLP0 | 32 / 128 | 11 (2.74) | 2,104 | 78 | **4**: 115/115, 396/405 (0.954) | table[tok, ptr0] + slope fails 2 tests (0.896, 0.888) |
| 19n MLP1 | 32 / 128 | 7 (2.2) | 1,458 | 60 | **2**: 115/115, 396/405 (0.954); 1: 393/405 (0.944) | table[pos] + slope fails 1 test (0.893) |
| 103 MLP0 | 24 / 96 | 10 (3.4) | 4,607 | 66 | none up to 8 (clean 0.70 at 8) | table[pos] + slope fails 3 tests (0.70-0.79) |
| 103 MLP1 | 24 / 96 | 12 (6.06) | 9,316 | 66 | none up to 8 (clean 0.87 at 8) | table[pos] + slope fails 3 tests (0.23-0.84) |
| 103 MLP2 | 24 / 96 | 14 (5.02) | 28,820 | 59 | 1 direction passes clean 1.0 and 256/258 singles; **no rank up to 8 passes the two L2H0 deletions** (0.60 -> 0.72) or pairs (CP99 0.87 -> 0.89) | table[pos] + slope fails the same 2 tests (0.67-0.69) |

## Three kinds of MLP

1. **Low-dimensional and passing (14 MLP0/1, 19n MLP0/1).** The MLP is a function of 1-6 numbers read linearly from
   its input. On 19n MLP0 the 4 numbers are program variables: token + L0H0 pointer + position explain 99.7% of
   their variance, and a 121-row table of affine maps keyed on them passes (115/115, 395/405, CP99 0.951).
   Note 14 MLP1: the clean input is 2-D, but 6 directions are needed; the extra directions carry no clean variance
   and matter only under interventions (gdelete L0H0 / gdelete MLP0 = 0.0 without them). Clean variance is the wrong
   criterion for choosing directions.
2. **High-dimensional (103 MLP0, MLP1).** Input spread over 10-12 directions with several thousand patterns; nearly
   the whole clean input is needed even for clean agreement. No low-direction or table form is close.
3. **Easy except in a near-tie regime (103 MLP2).** One direction reproduces clean behaviour and 256 of 258 single
   tests. The only failures are the L2H0 deletions and pairs containing them, the fragile tests of M12 (68% / 62% of
   rows near-tie). More directions help slowly (0.60 -> 0.72 at 8). Same wall as the M11-S transcoder sweep.

## Consequences for Stage B (transcoder experiments)

- Target MLPs: 103 MLP0 / MLP1 (no readable form) and 103 MLP2 under L2H0 deletions (precision in a near-tie regime).
  14 and 19n MLPs already have readable forms and serve as controls with known answers.
- Directions must be chosen by downstream effect under interventions, not clean variance (14 MLP1), and errors must
  be weighted by output direction (14 MLP0 budget result) -> motivates B2 (loss) before B3 (architecture).
- Open: none of the 19n / 103 forms has been tested inside a pruned program (none exists yet for those models).
