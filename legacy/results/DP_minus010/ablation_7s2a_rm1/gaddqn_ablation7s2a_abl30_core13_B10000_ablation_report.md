# Ablation analysis: gaddqn_ablation7s2a_abl30_core13_B10000_runs.csv

- columns used: config=`Config`, seed=`Seed`, F=`BestF`, conv=`ConvCall`
- variants = 13, seeds used = 30 (3001..3030)
- reference = FULL7_DDQN; BKS = 373.789922; alpha = 0.05
- families (each with its own Friedman and Holm): component = GA_ONLY, NO_STATE_DDQN, RANDOM_50, A1_ONLY, A2_ONLY; state = DROP_S1, DROP_S2, DROP_S3, DROP_S4, DROP_S5, DROP_S6, DROP_S7

## Descriptive (order as run)

|  | N | Mean | STD | Median | Best | Worst | Fail<371 | T2hits | MeanRPD | MeanConv | A2Share | family | pHolm_F | sig_F | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FULL7_DDQN | 30 | 373.7 | 0.04251 | 373.7 | 373.8 | 373.6 | 0 | 23 | 0.01509 | 6169 | 0.3515 |  |  |  |  |  |
| NO_STATE_DDQN | 30 | 370.9 | 5.712 | 373.7 | 373.8 | 357.2 | 7 | 18 | 0.7724 | 7805 | 0.09314 | component | 0.2213 | n.s. | 0.01328 | slower |
| DROP_S1 | 30 | 373.7 | 0.05608 | 373.7 | 373.8 | 373.6 | 0 | 26 | 0.01236 | 7713 | 0.3418 | state | 1 | n.s. | 0.05328 | n.s. |
| DROP_S2 | 30 | 373.7 | 0.04949 | 373.7 | 373.8 | 373.6 | 0 | 23 | 0.0156 | 6644 | 0.3457 | state | 1 | n.s. | 0.3145 | n.s. |
| DROP_S3 | 30 | 373.7 | 0.06444 | 373.7 | 373.8 | 373.6 | 0 | 20 | 0.01894 | 6760 | 0.3759 | state | 1 | n.s. | 0.3145 | n.s. |
| DROP_S4 | 30 | 373.7 | 0.06287 | 373.7 | 373.8 | 373.6 | 0 | 17 | 0.02226 | 7292 | 0.3925 | state | 0.5933 | n.s. | 0.07269 | n.s. |
| DROP_S5 | 30 | 373.7 | 0.4342 | 373.7 | 373.8 | 371.4 | 0 | 23 | 0.03296 | 6813 | 0.3639 | state | 1 | n.s. | 0.3145 | n.s. |
| DROP_S6 | 30 | 373.7 | 0.05748 | 373.7 | 373.8 | 373.6 | 0 | 23 | 0.01476 | 7248 | 0.3795 | state | 1 | n.s. | 0.2748 | n.s. |
| DROP_S7 | 30 | 373.7 | 0.0478 | 373.7 | 373.8 | 373.6 | 0 | 25 | 0.01275 | 7375 | 0.2829 | state | 1 | n.s. | 0.05328 | n.s. |
| A1_ONLY | 30 | 363.3 | 6.637 | 366.7 | 373.8 | 346.3 | 26 | 2 | 2.801 | 8841 | 0 | component | 1.151e-05 | worse | 1.259e-06 | slower |
| A2_ONLY | 30 | 373.1 | 0.9852 | 373.5 | 373.7 | 369.3 | 1 | 2 | 0.196 | 8013 | 1 | component | 1.675e-05 | worse | 0.002394 | slower |
| RANDOM_50 | 30 | 373.7 | 0.0544 | 373.7 | 373.8 | 373.6 | 0 | 21 | 0.01771 | 6297 | 0.5013 | component | 0.313 | n.s. | 0.6702 | n.s. |
| GA_ONLY | 30 | 357.3 | 5.006 | 357.6 | 366.2 | 347 | 30 | 0 | 4.419 | 9239 |  | component | 9.313e-09 | worse | 2.328e-07 | slower |

smallest possible exact Wilcoxon p with n = 30: 1.9e-09

## Family `component`: FULL7_DDQN + 5 variants, 30 seeds

Friedman chi2 = 99.898, df = 5, p = 5.55e-20;  Iman-Davenport F = 57.823, p = 0
mean Friedman rank (1 = best): FULL7_DDQN 1.90, RANDOM_50 2.22, NO_STATE_DDQN 2.70, A2_ONLY 3.68, A1_ONLY 4.80, GA_ONLY 5.70

Wilcoxon signed-rank vs FULL7_DDQN (two-sided), Holm over 5 comparisons. win/tie/loss = seeds where the variant is better / equal / worse. Ties are dropped by the test.

|  | meanDiffF | win | tie | loss | W_F | p_F | FriedmanRank | meanDiffConv | W_conv | p_conv | pHolm_F | sig_F | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GA_ONLY | -16.46 | 0 | 0 | 30 | 0 | 1.863e-09 | 5.7 | 3070 | 8 | 4.657e-08 | 9.313e-09 | worse | 2.328e-07 | slower |
| NO_STATE_DDQN | -2.831 | 12 | 2 | 16 | 133 | 0.1107 | 2.7 | 1636 | 103 | 0.00664 | 0.2213 | n.s. | 0.01328 | slower |
| RANDOM_50 | -0.009814 | 6 | 9 | 15 | 86.5 | 0.313 | 2.217 | 128.1 | 211 | 0.6702 | 0.313 | n.s. | 0.6702 | n.s. |
| A1_ONLY | -10.41 | 2 | 0 | 28 | 5 | 2.877e-06 | 4.8 | 2672 | 16 | 3.148e-07 | 1.151e-05 | worse | 1.259e-06 | slower |
| A2_ONLY | -0.6762 | 0 | 3 | 27 | 0 | 5.584e-06 | 3.683 | 1844 | 76 | 0.0007979 | 1.675e-05 | worse | 0.002394 | slower |

## Family `state`: FULL7_DDQN + 7 variants, 30 seeds

Friedman chi2 = 11.009, df = 7, p = 0.138;  Iman-Davenport F = 1.604, p = 0.136
mean Friedman rank (1 = best): DROP_S5 3.90, DROP_S7 4.00, DROP_S1 4.02, DROP_S6 4.33, DROP_S2 4.60, FULL7_DDQN 4.80, DROP_S3 5.02, DROP_S4 5.33

Wilcoxon signed-rank vs FULL7_DDQN (two-sided), Holm over 7 comparisons. win/tie/loss = seeds where the variant is better / equal / worse. Ties are dropped by the test.

|  | meanDiffF | win | tie | loss | W_F | p_F | FriedmanRank | meanDiffConv | W_conv | p_conv | pHolm_F | sig_F | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DROP_S1 | 0.01018 | 14 | 8 | 8 | 88.5 | 0.2163 | 4.017 | 1544 | 107 | 0.008705 | 1 | n.s. | 0.05328 | n.s. |
| DROP_S2 | -0.001937 | 11 | 8 | 11 | 123.5 | 0.9224 | 4.6 | 475.2 | 160 | 0.1403 | 1 | n.s. | 0.3145 | n.s. |
| DROP_S3 | -0.01441 | 9 | 12 | 9 | 60 | 0.2663 | 5.017 | 591.4 | 153 | 0.1048 | 1 | n.s. | 0.3145 | n.s. |
| DROP_S4 | -0.02683 | 9 | 5 | 16 | 98.5 | 0.08475 | 5.333 | 1123 | 115 | 0.01454 | 0.5933 | n.s. | 0.07269 | n.s. |
| DROP_S5 | -0.0668 | 13 | 8 | 9 | 105 | 0.4849 | 3.9 | 643.7 | 171 | 0.2129 | 1 | n.s. | 0.3145 | n.s. |
| DROP_S6 | 0.001233 | 14 | 8 | 8 | 120.5 | 0.8452 | 4.333 | 1079 | 144 | 0.06871 | 1 | n.s. | 0.2748 | n.s. |
| DROP_S7 | 0.008721 | 16 | 7 | 7 | 102.5 | 0.2789 | 4 | 1206 | 105 | 0.007612 | 1 | n.s. | 0.05328 | n.s. |
