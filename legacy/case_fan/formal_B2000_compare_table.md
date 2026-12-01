| Algorithm | Best | Mean | SD | Worst | Friedman rank | Wilcoxon p (Holm) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GA+DDQN (proposed)** | 830.142 | 830.142 | 0.000 | 830.142 | 1.58 | Ref. | 0.45 |
| QL-PSO | 830.142 | 819.464 | 6.012 | 807.144 | 4.00 | **<0.001** | 0.01 |
| QL-GA | 830.142 | 827.520 | 4.392 | 817.107 | 2.32 | **0.002** | 0.01 |
| DMACO | 830.142 | 829.121 | 1.794 | 821.542 | 2.42 | **<0.001** | 0.02 |
| MBO-QL | 830.142 | 813.967 | 7.367 | 799.063 | 4.68 | **<0.001** | 0.01 |

Ceiling fan case, NFE = 2000, 30 runs per algorithm (common seeds). Friedman test: chi2 = 88.97, df = 4, p = 2.18e-18; mean rank 1 = best. Wilcoxon signed-rank vs GA+DDQN (proposed), two-sided, paired by seed, Holm-adjusted over 4 comparisons; bold = p < 0.05. Time = mean wall-clock seconds per run; every run is single-threaded and all algorithms were run one at a time on the same machine.
