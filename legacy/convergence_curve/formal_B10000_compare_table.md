| Algorithm | Best | Mean | SD | Worst | Friedman rank | Wilcoxon p (Holm) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GA+DDQN (proposed)** | 373.790 | 373.743 | 0.055 | 373.630 | 1.00 | Ref. | 3.79 |
| QL-PSO | 364.753 | 352.502 | 4.799 | 344.546 | 3.27 | **<0.001** | 0.19 |
| QL-GA | 358.776 | 352.082 | 4.280 | 345.711 | 3.17 | **<0.001** | 0.20 |
| DMACO | 362.034 | 347.707 | 4.066 | 344.340 | 4.43 | **<0.001** | 0.48 |
| MBO-QL | 359.941 | 352.620 | 2.902 | 345.875 | 3.13 | **<0.001** | 0.20 |

Desk fan case, NFE = 10000, 30 runs per algorithm (common seeds). Friedman test: chi2 = 74.05, df = 4, p = 3.16e-15; mean rank 1 = best. Wilcoxon signed-rank vs GA+DDQN (proposed), two-sided, paired by seed, Holm-adjusted over 4 comparisons; bold = p < 0.05. Time = mean wall-clock seconds per run; every run is single-threaded and all algorithms were run one at a time on the same machine.
