| Algorithm | Best | Mean | SD | Worst | Friedman rank | Wilcoxon p (Holm) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GA+DDQN (proposed)** | 830.142 | 830.142 | 0.000 | 830.142 | 1.13 | Ref. | 0.14 |
| QL-PSO | 827.758 | 813.980 | 7.254 | 793.146 | 3.80 | **<0.001** | 0.00 |
| QL-GA | 830.142 | 818.420 | 8.280 | 803.012 | 3.08 | **<0.001** | 0.01 |
| DMACO | 830.142 | 825.113 | 5.106 | 812.935 | 2.18 | **<0.001** | 0.01 |
| MBO-QL | 818.855 | 802.233 | 9.426 | 783.320 | 4.80 | **<0.001** | 0.01 |

Ceiling fan case, NFE = 1000, 30 runs per algorithm (common seeds). Friedman test: chi2 = 98.09, df = 4, p = 2.5e-20; mean rank 1 = best. Wilcoxon signed-rank vs GA+DDQN (proposed), two-sided, paired by seed, Holm-adjusted over 4 comparisons; bold = p < 0.05. Time = mean wall-clock seconds per run; every run is single-threaded and all algorithms were run one at a time on the same machine.
