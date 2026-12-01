| Algorithm | Best | Mean | SD | Worst | Friedman rank | Wilcoxon p (Holm) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GA+DDQN (proposed)** | 373.790 | 373.790 | 0.000 | 373.790 | 1.02 | Ref. | 11.26 |
| QL-PSO | 373.790 | 361.212 | 6.503 | 346.733 | 3.12 | **<0.001** | 0.86 |
| QL-GA | 365.076 | 354.964 | 4.718 | 347.000 | 4.18 | **<0.001** | 0.88 |
| DMACO | 369.521 | 358.676 | 5.552 | 347.136 | 3.87 | **<0.001** | 1.99 |
| MBO-QL | 373.396 | 361.004 | 4.252 | 356.902 | 2.82 | **<0.001** | 0.80 |

Desk fan case, NFE = 40000, 30 runs per algorithm (common seeds). Friedman test: chi2 = 73.83, df = 4, p = 3.52e-15; mean rank 1 = best. Wilcoxon signed-rank vs GA+DDQN (proposed), two-sided, paired by seed, Holm-adjusted over 4 comparisons; bold = p < 0.05. Time = mean wall-clock seconds per run; every run is single-threaded and all algorithms were run one at a time on the same machine.
