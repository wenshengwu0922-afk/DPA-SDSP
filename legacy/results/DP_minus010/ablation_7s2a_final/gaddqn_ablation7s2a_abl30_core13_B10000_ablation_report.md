# Ablation analysis: gaddqn_ablation7s2a_abl30_core13_B10000_runs.csv

- columns used: config=`Config`, seed=`Seed`, F=`BestF`, conv=`ConvCall`
- variants = 13, seeds used = 30 (3001..3030)
- reference = FULL7_DDQN; BKS = 373.789922; alpha = 0.05
- families (each with its own Friedman and Holm): component = GA_ONLY, NO_STATE_DDQN, RANDOM_50, A1_ONLY, A2_ONLY; state = DROP_S1, DROP_S2, DROP_S3, DROP_S4, DROP_S5, DROP_S6, DROP_S7

## Descriptive (order as run)

|  | N | Mean | STD | Median | Best | Worst | Fail<371 | T2hits | MeanRPD | MeanConv | A2Share | family | pHolm_F | sig_F | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FULL7_DDQN | 30 | 372.2 | 4.343 | 373.7 | 373.8 | 357.6 | 4 | 19 | 0.4285 | 7433 | 0.1737 |  |  |  |  |  |
| NO_STATE_DDQN | 30 | 369.3 | 6.561 | 373.7 | 373.8 | 357.3 | 11 | 14 | 1.212 | 7566 | 0.07603 | component | 0.1482 | n.s. | 0.8799 | n.s. |
| DROP_S1 | 30 | 372.1 | 4.473 | 373.7 | 373.8 | 357.3 | 4 | 16 | 0.4517 | 8140 | 0.1668 | state | 1 | n.s. | 1 | n.s. |
| DROP_S2 | 30 | 372.4 | 3.789 | 373.7 | 373.8 | 357.6 | 4 | 18 | 0.377 | 7504 | 0.1675 | state | 1 | n.s. | 1 | n.s. |
| DROP_S3 | 30 | 373.5 | 1.249 | 373.7 | 373.8 | 366.9 | 1 | 19 | 0.07946 | 7366 | 0.1804 | state | 1 | n.s. | 1 | n.s. |
| DROP_S4 | 30 | 373.2 | 2.956 | 373.7 | 373.8 | 357.5 | 1 | 19 | 0.1626 | 7522 | 0.2017 | state | 1 | n.s. | 1 | n.s. |
| DROP_S5 | 30 | 373 | 3.154 | 373.7 | 373.8 | 357.6 | 2 | 21 | 0.2175 | 7148 | 0.1688 | state | 1 | n.s. | 1 | n.s. |
| DROP_S6 | 30 | 371.8 | 5.048 | 373.7 | 373.8 | 357.3 | 4 | 13 | 0.5197 | 7575 | 0.1596 | state | 1 | n.s. | 1 | n.s. |
| DROP_S7 | 30 | 372.2 | 4.395 | 373.7 | 373.8 | 357.2 | 4 | 15 | 0.4365 | 7850 | 0.1634 | state | 1 | n.s. | 1 | n.s. |
| A1_ONLY | 30 | 363.3 | 6.637 | 366.7 | 373.8 | 346.3 | 26 | 2 | 2.801 | 8841 | 0 | component | 0.0004408 | worse | 0.02413 | slower |
| A2_ONLY | 30 | 373.1 | 0.9852 | 373.5 | 373.7 | 369.3 | 1 | 2 | 0.196 | 8013 | 1 | component | 0.0864 | n.s. | 0.8799 | n.s. |
| RANDOM_50 | 30 | 373.7 | 0.0544 | 373.7 | 373.8 | 373.6 | 0 | 21 | 0.01771 | 6297 | 0.5013 | component | 0.5843 | n.s. | 0.1648 | n.s. |
| GA_ONLY | 30 | 357.3 | 5.006 | 357.6 | 366.2 | 347 | 30 | 0 | 4.419 | 9239 |  | component | 9.313e-09 | worse | 0.0003528 | slower |

smallest possible exact Wilcoxon p with n = 30: 1.9e-09

## Family `component`: FULL7_DDQN + 5 variants, 30 seeds

Friedman chi2 = 84.985, df = 5, p = 7.58e-17;  Iman-Davenport F = 37.908, p = 0
mean Friedman rank (1 = best): RANDOM_50 2.07, FULL7_DDQN 2.17, NO_STATE_DDQN 3.13, A2_ONLY 3.43, A1_ONLY 4.57, GA_ONLY 5.63

Wilcoxon signed-rank vs FULL7_DDQN (two-sided), Holm over 5 comparisons. win/tie/loss = seeds where the variant is better / equal / worse. Ties are dropped by the test.

|  | meanDiffF | win | tie | loss | W_F | p_F | FriedmanRank | meanDiffConv | W_conv | p_conv | pHolm_F | sig_F | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GA_ONLY | -14.91 | 0 | 0 | 30 | 0 | 1.863e-09 | 5.633 | 1806 | 52 | 7.057e-05 | 9.313e-09 | worse | 0.0003528 | slower |
| NO_STATE_DDQN | -2.929 | 7 | 8 | 15 | 71.5 | 0.07412 | 3.133 | 133.3 | 209 | 0.6408 | 0.1482 | n.s. | 0.8799 | n.s. |
| RANDOM_50 | 1.535 | 11 | 4 | 15 | 154 | 0.5843 | 2.067 | -1136 | 139 | 0.05492 | 0.5843 | n.s. | 0.1648 | n.s. |
| A1_ONLY | -8.869 | 5 | 0 | 25 | 44.5 | 0.0001102 | 4.567 | 1408 | 99 | 0.006034 | 0.0004408 | worse | 0.02413 | slower |
| A2_ONLY | 0.869 | 5 | 2 | 23 | 107 | 0.0288 | 3.433 | 580.3 | 194 | 0.44 | 0.0864 | n.s. | 0.8799 | n.s. |

## Family `state`: FULL7_DDQN + 7 variants, 30 seeds

Friedman chi2 = 7.317, df = 7, p = 0.397;  Iman-Davenport F = 1.047, p = 0.4
mean Friedman rank (1 = best): DROP_S5 3.87, FULL7_DDQN 4.08, DROP_S3 4.27, DROP_S4 4.28, DROP_S2 4.63, DROP_S1 4.83, DROP_S7 4.92, DROP_S6 5.12

Wilcoxon signed-rank vs FULL7_DDQN (two-sided), Holm over 7 comparisons. win/tie/loss = seeds where the variant is better / equal / worse. Ties are dropped by the test.

|  | meanDiffF | win | tie | loss | W_F | p_F | FriedmanRank | meanDiffConv | W_conv | p_conv | pHolm_F | sig_F | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DROP_S1 | -0.08682 | 11 | 6 | 13 | 123.5 | 0.4488 | 4.833 | 707.2 | 163 | 0.1579 | 1 | n.s. | 1 | n.s. |
| DROP_S2 | 0.1923 | 9 | 6 | 15 | 136 | 0.6891 | 4.633 | 71.6 | 227 | 0.9193 | 1 | n.s. | 1 | n.s. |
| DROP_S3 | 1.305 | 13 | 6 | 11 | 128 | 0.5291 | 4.267 | -67 | 213 | 0.7 | 1 | n.s. | 1 | n.s. |
| DROP_S4 | 0.9937 | 10 | 5 | 15 | 162 | 0.9893 | 4.283 | 88.7 | 231 | 0.9838 | 1 | n.s. | 1 | n.s. |
| DROP_S5 | 0.7885 | 12 | 6 | 12 | 119.5 | 0.3834 | 3.867 | -285.3 | 207 | 0.612 | 1 | n.s. | 1 | n.s. |
| DROP_S6 | -0.341 | 9 | 5 | 16 | 120.5 | 0.2582 | 5.117 | 142.2 | 210 | 0.6554 | 1 | n.s. | 1 | n.s. |
| DROP_S7 | -0.02989 | 9 | 5 | 16 | 124.5 | 0.3062 | 4.917 | 416.7 | 190 | 0.3931 | 1 | n.s. | 1 | n.s. |
