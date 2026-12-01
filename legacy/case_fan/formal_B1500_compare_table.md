| Algorithm | Best | Mean | SD | Worst | Friedman rank | Wilcoxon p (Holm) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GA+DDQN (proposed)** | 830.142 | 830.142 | 0.000 | 830.142 | 1.27 | Ref. | 0.22 |
| QL-PSO | 828.932 | 817.942 | 6.058 | 807.144 | 3.93 | **<0.001** | 0.01 |
| QL-GA | 830.142 | 824.910 | 5.175 | 816.055 | 2.63 | **<0.001** | 0.01 |
| DMACO | 830.142 | 827.160 | 3.844 | 816.214 | 2.45 | **<0.001** | 0.02 |
| MBO-QL | 827.758 | 809.387 | 8.512 | 794.787 | 4.72 | **<0.001** | 0.01 |

Ceiling fan case, NFE = 1500, 30 runs per algorithm (common seeds). Friedman test: chi2 = 91.22, df = 4, p = 7.26e-19; mean rank 1 = best. Wilcoxon signed-rank vs GA+DDQN (proposed), two-sided, paired by seed, Holm-adjusted over 4 comparisons; bold = p < 0.05. Time = mean wall-clock seconds per run; every run is single-threaded and all algorithms were run one at a time on the same machine.
