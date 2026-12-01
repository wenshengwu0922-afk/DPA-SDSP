# Desk fan problem experiments (sens_B20000_runs.csv)

- seeds per scenario: 10; plan = best seed of each scenario
- decoded-sequence check: all OK

## Table 1  Value of modelling accumulated damage

| Model used for planning | Planned F | F under full model | k* | Loss vs full (%) |
|---:|---:|---:|---:|---:|
| With accumulated damage (full) | 373.790 | 373.790 | 29 | 0.00 |
| Without accumulated damage (pi = 0) | 422.934 | 364.296 | 39 | 2.54 |

Planned F = objective the planner believes; F under full model = the same plan (same sequence, same stop k) evaluated with accumulated damage. Per seed: mean loss = 7.515 (SD 3.652), Wilcoxon signed-rank p = 0.00195, plans worse on 10/10 seeds.

## Table 2  Residue recovery ratio r3 (w = 0.1500)

| r3 | F | k* | Revenue | DisCost | Residual | ExpDestructive |
|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 323.546 | 39 | 468.90 | 164.59 | 19.23 | 18.44 |
| 0.40 | 338.072 | 39 | 477.02 | 164.59 | 25.64 | 18.44 |
| 0.50 | 352.799 | 29 | 405.51 | 125.84 | 73.13 | 13.77 |
| 0.60 | 373.790 | 29 | 411.87 | 125.84 | 87.76 | 13.77 |
| 0.70 | 394.780 | 29 | 418.23 | 125.84 | 102.38 | 13.77 |
| 0.80 | 415.787 | 29 | 424.53 | 125.75 | 117.01 | 13.73 |

## Table 3  Unit disassembly cost w (r3 = 0.60)

| w | F | k* | Revenue | DisCost | Residual | ExpDestructive |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0750 | 458.552 | 52 | 567.88 | 109.33 | 0.00 | 24.33 |
| 0.1125 | 408.270 | 39 | 493.25 | 123.44 | 38.45 | 18.44 |
| 0.1500 | 373.790 | 29 | 411.87 | 125.84 | 87.76 | 13.77 |
| 0.1875 | 342.331 | 29 | 411.87 | 157.30 | 87.76 | 13.77 |
| 0.2250 | 310.872 | 29 | 411.87 | 188.75 | 87.76 | 13.77 |
| 0.3000 | 247.996 | 29 | 411.74 | 251.50 | 87.76 | 13.73 |

Revenue = expected recovery value of the removed parts; DisCost = expected disassembly cost; Residual = expected residue value; F = Revenue - DisCost + Residual; ExpDestructive = expected number of destructive removals before k*.

## Grid  k* over r3 (rows) x w (columns)

| r3 | w=0.075 | w=0.1125 | w=0.15 | w=0.1875 | w=0.225 | w=0.3 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.80 | 46 | 29 | 29 | 29 | 8 | 8 |
| 0.70 | 52 | 29 | 29 | 29 | 29 | 8 |
| 0.60 | 52 | 39 | 29 | 29 | 29 | 29 |
| 0.50 | 52 | 52 | 29 | 29 | 29 | 29 |
| 0.40 | 52 | 52 | 39 | 29 | 29 | 29 |
| 0.30 | 52 | 52 | 39 | 39 | 29 | 29 |

