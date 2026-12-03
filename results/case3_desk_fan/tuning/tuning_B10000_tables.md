# Parameter tuning results (Case 3, E_max = 10,000)

## Stage 1  Grid screening (seeds 1001–1010)

| Method | Stage | Configurations | Rank-1 mean |
|---|---|---:|---:|
| QL-PSO | 1a search parameters | 720 | 359.509 |
| QL-PSO | 1b learning parameters | 384 | 360.388 |
| QL-GA | full grid | 1,296 | 355.116 |
| DMACO | full grid | 768 | 355.138 |
| MBO-QL | full grid | 2,022 | 358.403 |

## Stage 2  Confirmation: QL-PSO (seeds 2001–2030)

| Screening rank | K | alpha | gamma | epsilon | exchange_rate | gbest_ox_rate | dedupe | Mean | Std | Best | p value |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 0.005 | 0 | 0.2 | 0.1 | 0.1 | 0 | 358.461 | 6.026 | 371.656 | — |
| 4 | 5 | 0.05 | 0.5 | 0.3 | 0.1 | 0.1 | 0 | 357.419 | 5.485 | 369.556 | — |
| 3 | 5 | 0.001 | 0.95 | 0.2 | 0.1 | 0.1 | 0 | 356.848 | 5.781 | 371.766 | — |
| 2 | 5 | 0.2 | 0.5 | 0.2 | 0.1 | 0.1 | 0 | 356.098 | 5.576 | 369.507 | — |
| 5 | 5 | 0.2 | 0 | 0.2 | 0.1 | 0.1 | 0 | 355.191 | 6.598 | 373.309 | — |
| Friedman p = 0.610 | | | | | | | | | | | |

## Stage 2  Confirmation: QL-GA (seeds 2001–2030)

| Screening rank | pc | pm | alpha | gamma | Mean | Std | Best | p value |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.8 | 0.3 | 0.7 | 0 | 356.328 | 3.497 | 365.264 | — |
| 2 | 0.95 | 0.3 | 0.7 | 0 | 355.888 | 5.887 | 371.731 | — |
| 4 | 0.95 | 0.3 | 0.05 | 0 | 355.804 | 5.517 | 371.731 | — |
| 5 | 0.95 | 0.3 | 0.05 | 0.3 | 355.804 | 5.517 | 371.731 | — |
| 3 | 0.9 | 0.3 | 0.7 | 0 | 354.981 | 5.460 | 371.809 | — |
| Friedman p = 0.604 | | | | | | | | |

## Stage 2  Confirmation: DMACO (seeds 2001–2030)

| Screening rank | alpha | beta | gamma | rho | omega | r1_0 | r1_G | r2_0 | r2_G | r3_0 | r3_G | Mean | Std | Best | p value |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2 | 1.5 | 0.5 | 0.05 | 10 | 0.2 | 0 | 1 | 0.5 | 0.8 | 0.8 | 355.145 | 5.252 | 364.796 | — |
| 5 | 2 | 2 | 0.5 | 0 | 30 | 0.2 | 0 | 1 | 0.5 | 0.8 | 0.8 | 353.751 | 6.903 | 371.131 | — |
| 2 | 2 | 1.5 | 0.5 | 0.05 | 30 | 0.2 | 0 | 1 | 0.5 | 0.8 | 0.8 | 353.169 | 5.476 | 364.259 | — |
| 1 | 2 | 2 | 0.4 | 0 | 50 | 0.3 | 0.1 | 1 | 0.5 | 0.7 | 0.7 | 352.348 | 6.546 | 365.408 | — |
| 4 | 1.5 | 2 | 0.4 | 0 | 10 | 0.2 | 0 | 1 | 0.5 | 0.7 | 0.7 | 351.385 | 4.830 | 364.787 | — |
| Friedman p = 0.065 | | | | | | | | | | | | | | | |

## Stage 2  Confirmation: MBO-QL (seeds 2001–2030)

| Screening rank | variant | k | x | m | alpha | gamma | q0 | Mean | Std | Best | p value |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 5 | 3 | 20 | 0.9 | 0.1 | 1 | 356.758 | 3.767 | 367.138 | — |
| 1 | 2 | 5 | 3 | 20 | 0.9 | 0.1 | 1 | 356.327 | 4.482 | 368.839 | — |
| 5 | 1 | 5 | 4 | 10 | 0.1 | 0.1 | 0 | 355.932 | 3.741 | 362.103 | — |
| 4 | 2 | 3 | 1 | 10 | 0.5 | 0.3 | 1 | 355.852 | 3.332 | 363.948 | — |
| 3 | 1 | 3 | 2 | 10 | 0.1 | 0.9 | 1 | 354.902 | 3.687 | 363.948 | — |
| Friedman p = 0.583 | | | | | | | | | | | |

## Selected parameters (Table 8)

- **QL-PSO**: K = 5, alpha = 0.005, gamma = 0, epsilon = 0.2, exchange_rate = 0.1, gbest_ox_rate = 0.1, dedupe = 0 (screening rank 1; confirmation mean 358.461)
- **QL-GA**: pc = 0.8, pm = 0.3, alpha = 0.7, gamma = 0 (screening rank 1; confirmation mean 356.328)
- **DMACO**: alpha = 2, beta = 1.5, gamma = 0.5, rho = 0.05, omega = 10, r1_0 = 0.2, r1_G = 0, r2_0 = 1, r2_G = 0.5, r3_0 = 0.8, r3_G = 0.8 (screening rank 3; confirmation mean 355.145)
- **MBO-QL**: variant = 1, k = 5, x = 3, m = 20, alpha = 0.9, gamma = 0.1, q0 = 1 (screening rank 2; confirmation mean 356.758)
