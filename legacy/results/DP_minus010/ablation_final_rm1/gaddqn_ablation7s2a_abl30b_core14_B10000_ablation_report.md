# Ablation analysis: gaddqn_ablation7s2a_abl30b_core14_B10000_runs.csv

- columns used: config=`Config`, seed=`Seed`, F=`BestF`, conv=`ConvCall`
- variants = 14, seeds used = 30 (4001..4030)
- reference = FULL7_DDQN; BKS = 373.789922; alpha = 0.05
- families (each with its own Friedman and Holm): component = GA_ONLY, NO_STATE_DDQN, RANDOM_50, A1_ONLY, A2_ONLY; state = DROP_S1, DROP_S2, DROP_S3, DROP_S4, DROP_S5, DROP_S6, DROP_S7; reward = FULL7_NOCLIP

## Descriptive (order as run)

|  | N | Mean | STD | Median | Best | Worst | Fail<371 | T2hits | MeanRPD | MeanConv | A2Share | family | pHolm_F | sig_F | pHolm_fail | sig_fail | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FULL7_DDQN | 30 | 373.5 | 1.252 | 373.7 | 373.8 | 367 | 1 | 20 | 0.08546 | 7262 | 0.2155 |  |  |  |  |  |  |  |
| NO_STATE_DDQN | 30 | 372.5 | 3.467 | 373.7 | 373.8 | 357.7 | 4 | 20 | 0.3359 | 7629 | 0.09635 | component | 0.6718 | n.s. | 1 | n.s. | 1 | n.s. |
| DROP_S1 | 30 | 373.7 | 0.05128 | 373.8 | 373.8 | 373.6 | 0 | 23 | 0.01163 | 6982 | 0.2161 | state | 0.7392 | n.s. | 1 | n.s. | 1 | n.s. |
| DROP_S2 | 30 | 373.8 | 0.04627 | 373.8 | 373.8 | 373.6 | 0 | 26 | 0.009222 | 7224 | 0.2156 | state | 0.5647 | n.s. | 1 | n.s. | 1 | n.s. |
| DROP_S3 | 30 | 373.8 | 0.04515 | 373.8 | 373.8 | 373.6 | 0 | 26 | 0.009748 | 7274 | 0.2209 | state | 0.5504 | n.s. | 1 | n.s. | 1 | n.s. |
| DROP_S4 | 30 | 373.7 | 0.0564 | 373.7 | 373.8 | 373.6 | 0 | 23 | 0.01472 | 6320 | 0.2215 | state | 1 | n.s. | 1 | n.s. | 0.9431 | n.s. |
| DROP_S5 | 30 | 373.7 | 0.04443 | 373.7 | 373.8 | 373.6 | 0 | 25 | 0.01251 | 7357 | 0.2224 | state | 1 | n.s. | 1 | n.s. | 1 | n.s. |
| DROP_S6 | 30 | 373 | 3.174 | 373.7 | 373.8 | 357.7 | 2 | 24 | 0.2205 | 7202 | 0.2174 | state | 1 | n.s. | 1 | n.s. | 1 | n.s. |
| DROP_S7 | 30 | 373.7 | 0.05917 | 373.7 | 373.8 | 373.6 | 0 | 22 | 0.01512 | 6727 | 0.1977 | state | 1 | n.s. | 1 | n.s. | 1 | n.s. |
| A1_ONLY | 30 | 363.1 | 7.166 | 366.5 | 373.8 | 346.5 | 26 | 2 | 2.872 | 8718 | 0 | component | 1.266e-05 | worse | 7.511e-11 | more fails | 0.03936 | slower |
| A2_ONLY | 30 | 373 | 1.044 | 373.5 | 373.7 | 369.2 | 1 | 1 | 0.2108 | 7660 | 1 | component | 0.000876 | worse | 1 | n.s. | 1 | n.s. |
| RANDOM_50 | 30 | 373.7 | 0.05789 | 373.7 | 373.8 | 373.6 | 0 | 15 | 0.02162 | 7025 | 0.4993 | component | 0.6718 | n.s. | 1 | n.s. | 1 | n.s. |
| GA_ONLY | 30 | 358.9 | 6.018 | 357.3 | 373.7 | 347.2 | 27 | 1 | 3.982 | 9181 |  | component | 1.863e-08 | worse | 1.179e-11 | more fails | 0.0004428 | slower |
| FULL7_NOCLIP | 30 | 371.9 | 5.028 | 373.8 | 373.8 | 357.3 | 4 | 17 | 0.5087 | 7423 | 0.1012 | reward | 0.4008 | n.s. | 0.3533 | n.s. | 0.9515 | n.s. |

smallest possible exact Wilcoxon p with n = 30: 1.9e-09

## Family `component`: FULL7_DDQN + 5 variants, 30 seeds

Friedman chi2 = 103.867, df = 5, p = 8.08e-21;  Iman-Davenport F = 65.293, p = 0
mean Friedman rank (1 = best): FULL7_DDQN 1.98, NO_STATE_DDQN 2.28, RANDOM_50 2.28, A2_ONLY 3.92, A1_ONLY 4.92, GA_ONLY 5.62

Wilcoxon signed-rank vs FULL7_DDQN (two-sided), Holm over 5 comparisons. win/tie/loss = seeds where the variant is better / equal / worse. Ties are dropped by the test. Failure counts (F < 371) compared with Fisher's exact test, Holm within the family.

|  | meanDiffF | win | tie | loss | W_F | p_F | FriedmanRank | fail | fail_ref | p_fail | meanDiffConv | W_conv | p_conv | pHolm_F | sig_F | pHolm_fail | sig_fail | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GA_ONLY | -14.56 | 1 | 0 | 29 | 1 | 3.725e-09 | 5.617 | 27 | 1 | 2.357e-12 | 1919 | 54 | 8.857e-05 | 1.863e-08 | worse | 1.179e-11 | more fails | 0.0004428 | slower |
| NO_STATE_DDQN | -0.9362 | 10 | 6 | 14 | 120.5 | 0.3989 | 2.283 | 4 | 1 | 0.3533 | 367.4 | 195 | 0.4522 | 0.6718 | n.s. | 1 | n.s. | 1 | n.s. |
| RANDOM_50 | 0.2386 | 10 | 3 | 17 | 149 | 0.3359 | 2.283 | 0 | 1 | 1 | -237.4 | 224 | 0.8712 | 0.6718 | n.s. | 1 | n.s. | 1 | n.s. |
| A1_ONLY | -10.41 | 1 | 1 | 28 | 2 | 3.165e-06 | 4.917 | 26 | 1 | 1.878e-11 | 1456 | 107 | 0.00984 | 1.266e-05 | worse | 7.511e-11 | more fails | 0.03936 | slower |
| A2_ONLY | -0.4684 | 2 | 1 | 27 | 50 | 0.000292 | 3.917 | 1 | 1 | 1 | 398.5 | 195 | 0.4522 | 0.000876 | worse | 1 | n.s. | 1 | n.s. |

## Family `state`: FULL7_DDQN + 7 variants, 30 seeds

Friedman chi2 = 8.941, df = 7, p = 0.257;  Iman-Davenport F = 1.290, p = 0.257
mean Friedman rank (1 = best): DROP_S2 3.60, DROP_S3 4.12, DROP_S1 4.17, FULL7_DDQN 4.75, DROP_S5 4.78, DROP_S6 4.83, DROP_S7 4.85, DROP_S4 4.90

Wilcoxon signed-rank vs FULL7_DDQN (two-sided), Holm over 7 comparisons. win/tie/loss = seeds where the variant is better / equal / worse. Ties are dropped by the test. Failure counts (F < 371) compared with Fisher's exact test, Holm within the family.

|  | meanDiffF | win | tie | loss | W_F | p_F | FriedmanRank | fail | fail_ref | p_fail | meanDiffConv | W_conv | p_conv | pHolm_F | sig_F | pHolm_fail | sig_fail | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DROP_S1 | 0.276 | 15 | 7 | 8 | 90.5 | 0.1478 | 4.167 | 0 | 1 | 1 | -280.2 | 208 | 0.6263 | 0.7392 | n.s. | 1 | n.s. | 1 | n.s. |
| DROP_S2 | 0.285 | 17 | 6 | 7 | 91.5 | 0.09412 | 3.6 | 0 | 1 | 1 | -37.7 | 219 | 0.7922 | 0.5647 | n.s. | 1 | n.s. | 1 | n.s. |
| DROP_S3 | 0.283 | 14 | 6 | 10 | 88.5 | 0.07863 | 4.117 | 0 | 1 | 1 | 12 | 215 | 0.7303 | 0.5504 | n.s. | 1 | n.s. | 1 | n.s. |
| DROP_S4 | 0.2644 | 11 | 6 | 13 | 134 | 0.6472 | 4.9 | 0 | 1 | 1 | -941.7 | 159 | 0.1347 | 1 | n.s. | 1 | n.s. | 0.9431 | n.s. |
| DROP_S5 | 0.2727 | 14 | 4 | 12 | 132.5 | 0.2742 | 4.783 | 0 | 1 | 1 | 95.23 | 206 | 0.5978 | 1 | n.s. | 1 | n.s. | 1 | n.s. |
| DROP_S6 | -0.5047 | 10 | 5 | 15 | 160 | 0.9463 | 4.833 | 2 | 1 | 1 | -60.3 | 214 | 0.7151 | 1 | n.s. | 1 | n.s. | 1 | n.s. |
| DROP_S7 | 0.2629 | 13 | 3 | 14 | 173 | 0.7 | 4.85 | 0 | 1 | 1 | -534.9 | 188 | 0.3707 | 1 | n.s. | 1 | n.s. | 1 | n.s. |

## Family `reward`: FULL7_DDQN + 1 variants, 30 seeds

Wilcoxon signed-rank vs FULL7_DDQN (two-sided), Holm over 1 comparisons. win/tie/loss = seeds where the variant is better / equal / worse. Ties are dropped by the test. Failure counts (F < 371) compared with Fisher's exact test, Holm within the family.

|  | meanDiffF | win | tie | loss | W_F | p_F | FriedmanRank | fail | fail_ref | p_fail | meanDiffConv | W_conv | p_conv | pHolm_F | sig_F | pHolm_fail | sig_fail | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FULL7_NOCLIP | -1.582 | 12 | 4 | 14 | 142.5 | 0.4008 | 1.533 | 4 | 1 | 0.3533 | 161.4 | 229 | 0.9515 | 0.4008 | n.s. | 0.3533 | n.s. | 0.9515 | n.s. |
