| Algorithm | Best | Mean | SD | Worst | Friedman rank | Wilcoxon p (Holm) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GA+DDQN (proposed)** | 97.223 | 97.223 | 0.000 | 97.223 | 3.00 | Ref. | 0.03 |
| QL-PSO | 97.223 | 97.223 | 0.000 | 97.223 | 3.00 | 1.000 | 0.00 |
| QL-GA | 97.223 | 97.223 | 0.000 | 97.223 | 3.00 | 1.000 | 0.00 |
| DMACO | 97.223 | 97.223 | 0.000 | 97.223 | 3.00 | 1.000 | 0.00 |
| MBO-QL | 97.223 | 97.223 | 0.000 | 97.223 | 3.00 | 1.000 | 0.00 |

Flashlight case, NFE = 400, 30 runs per algorithm (common seeds). all algorithms returned the same F on every seed (Friedman test not applicable). Wilcoxon signed-rank vs GA+DDQN (proposed), two-sided, paired by seed, Holm-adjusted over 4 comparisons; bold = p < 0.05. Time = mean wall-clock seconds per run; every run is single-threaded and all algorithms were run one at a time on the same machine.
