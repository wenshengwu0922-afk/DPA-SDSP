| Algorithm | Best | Mean | SD | Worst | Friedman rank | Wilcoxon p (Holm) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GA+DDQN (proposed)** | 373.790 | 373.783 | 0.022 | 373.672 | 1.00 | Ref. | 6.20 |
| QL-PSO | 371.318 | 357.391 | 5.775 | 346.081 | 3.13 | **<0.001** | 0.32 |
| QL-GA | 364.035 | 354.026 | 4.757 | 346.456 | 3.60 | **<0.001** | 0.43 |
| DMACO | 373.176 | 355.057 | 7.056 | 345.446 | 4.00 | **<0.001** | 0.86 |
| MBO-QL | 366.769 | 357.271 | 3.012 | 352.816 | 3.27 | **<0.001** | 0.50 |

Desk fan case, NFE = 20000, 30 runs per algorithm (common seeds). Friedman test: chi2 = 65.39, df = 4, p = 2.13e-13; mean rank 1 = best. Wilcoxon signed-rank vs GA+DDQN (proposed), two-sided, paired by seed, Holm-adjusted over 4 comparisons; bold = p < 0.05. Time = mean wall-clock seconds per run; every run is single-threaded and all algorithms were run one at a time on the same machine.
