# Ablation analysis: gaddqn_ablation7s2a_abl50c_v5final_B10000_runs.csv

- columns used: config=`Config`, seed=`Seed`, F=`BestF`, conv=`ConvCall`
- variants = 9, seeds used = 50 (6001..6050)
- reference = V5_DDQN; BKS = 373.789922; alpha = 0.05
- families (each with its own Friedman and Holm): component = GA_ONLY, NO_STATE_DDQN, RANDOM_50, A1_ONLY, A2_ONLY; state = V5_NO_REL, V5_NO_S28, V5_NO_S05

## Descriptive (order as run)

|  | N | Mean | STD | Median | Best | Worst | Fail<371 | T2hits | BKShits | MeanRPD | MeanConv | A2Share | family | pHolm_F | sig_F | pHolm_fail | sig_fail | pHolm_bks | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V5_DDQN | 50 | 373.7 | 0.04898 | 373.7 | 373.8 | 373.6 | 0 | 40 | 10 | 0.01282 | 7567 | 0.246 |  |  |  |  |  |  |  |  |
| GA_ONLY | 50 | 359 | 5.48 | 357.6 | 371.9 | 346.7 | 48 | 0 | 0 | 3.952 | 8774 |  | component | 3.776e-09 | worse | 1.314e-25 | more fails | 0.005934 | 0.004078 | slower |
| NO_STATE_DDQN | 50 | 372.4 | 4.442 | 373.7 | 373.8 | 357.2 | 4 | 34 | 9 | 0.3599 | 6821 | 0.09342 | component | 0.1951 | n.s. | 0.3524 | n.s. | 1 | 0.3914 | n.s. |
| RANDOM_50 | 50 | 373.6 | 0.9735 | 373.7 | 373.8 | 366.8 | 1 | 31 | 3 | 0.05709 | 6936 | 0.4999 | component | 0.0199 | worse | 1 | n.s. | 0.1426 | 0.5909 | n.s. |
| A1_ONLY | 50 | 361 | 7.694 | 357.8 | 373.8 | 346.3 | 46 | 2 | 0 | 3.425 | 8852 | 0 | component | 3.776e-09 | worse | 2.508e-23 | more fails | 0.005934 | 0.01709 | slower |
| A2_ONLY | 50 | 372.9 | 0.892 | 373.5 | 373.7 | 371 | 0 | 0 | 0 | 0.2354 | 7293 | 1 | component | 3.776e-09 | worse | 1 | n.s. | 0.005934 | 0.5909 | n.s. |
| V5_NO_REL | 50 | 373.7 | 0.05161 | 373.7 | 373.8 | 373.6 | 0 | 40 | 10 | 0.01261 | 6681 | 0.2331 | state | 1 | n.s. | 1 | n.s. | 1 | 0.09859 | n.s. |
| V5_NO_S28 | 50 | 373.4 | 2.315 | 373.7 | 373.8 | 357.4 | 1 | 39 | 13 | 0.09906 | 7141 | 0.2466 | state | 1 | n.s. | 1 | n.s. | 1 | 0.4747 | n.s. |
| V5_NO_S05 | 50 | 373.8 | 0.04106 | 373.8 | 373.8 | 373.6 | 0 | 44 | 13 | 0.009443 | 7220 | 0.2478 | state | 0.4915 | n.s. | 1 | n.s. | 1 | 0.4747 | n.s. |

smallest possible exact Wilcoxon p with n = 50: 1.8e-15

## Family `component`: V5_DDQN + 5 variants, 50 seeds

Friedman chi2 = 192.386, df = 5, p = 1.21e-39;  Iman-Davenport F = 163.623, p = 0
mean Friedman rank (1 = best): V5_DDQN 1.81, NO_STATE_DDQN 2.12, RANDOM_50 2.43, A2_ONLY 3.89, A1_ONLY 5.15, GA_ONLY 5.60

Wilcoxon signed-rank vs V5_DDQN (two-sided), Holm over 5 comparisons. win/tie/loss = seeds where the variant is better / equal / worse. Ties are dropped by the test. Failure counts (F < 371) compared with Fisher's exact test, Holm within the family.

|  | meanDiffF | win | tie | loss | W_F | p_F | FriedmanRank | fail | fail_ref | p_fail | bks | bks_ref | p_bks | meanDiffConv | W_conv | p_conv | pHolm_F | sig_F | pHolm_fail | pHolm_bks | sig_fail | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GA_ONLY | -14.73 | 0 | 0 | 50 | 0 | 7.552e-10 | 5.6 | 48 | 0 | 2.629e-26 | 0 | 10 | 0.001187 | 1208 | 299 | 0.0008156 | 3.776e-09 | worse | 1.314e-25 | 0.005934 | more fails | 0.004078 | slower |
| NO_STATE_DDQN | -1.297 | 18 | 8 | 24 | 348 | 0.1951 | 2.12 | 4 | 0 | 0.1175 | 9 | 10 | 1 | -745.4 | 480 | 0.1305 | 0.1951 | n.s. | 0.3524 | 1 | n.s. | 0.3914 | n.s. |
| RANDOM_50 | -0.1655 | 11 | 10 | 29 | 218.5 | 0.009948 | 2.43 | 1 | 0 | 1 | 3 | 10 | 0.07131 | -630.6 | 528 | 0.2955 | 0.0199 | worse | 1 | 0.1426 | n.s. | 0.5909 | n.s. |
| A1_ONLY | -12.76 | 1 | 0 | 49 | 2.5 | 8.776e-10 | 5.15 | 46 | 0 | 6.269e-24 | 0 | 10 | 0.001187 | 1285 | 341.5 | 0.004271 | 3.776e-09 | worse | 2.508e-23 | 0.005934 | more fails | 0.01709 | slower |
| A2_ONLY | -0.832 | 1 | 1 | 48 | 1 | 1.18e-09 | 3.89 | 0 | 0 | 1 | 0 | 10 | 0.001187 | -274.2 | 563 | 0.472 | 3.776e-09 | worse | 1 | 0.005934 | n.s. | 0.5909 | n.s. |

## Family `state`: V5_DDQN + 3 variants, 50 seeds

Friedman chi2 = 2.209, df = 3, p = 0.53;  Iman-Davenport F = 0.733, p = 0.534
mean Friedman rank (1 = best): V5_NO_S05 2.29, V5_NO_REL 2.52, V5_DDQN 2.59, V5_NO_S28 2.60

Wilcoxon signed-rank vs V5_DDQN (two-sided), Holm over 3 comparisons. win/tie/loss = seeds where the variant is better / equal / worse. Ties are dropped by the test. Failure counts (F < 371) compared with Fisher's exact test, Holm within the family.

|  | meanDiffF | win | tie | loss | W_F | p_F | FriedmanRank | fail | fail_ref | p_fail | bks | bks_ref | p_bks | meanDiffConv | W_conv | p_conv | pHolm_F | sig_F | pHolm_fail | pHolm_bks | sig_fail | pHolm_conv | sig_conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V5_NO_REL | 0.0007805 | 19 | 10 | 21 | 406 | 0.957 | 2.52 | 0 | 0 | 1 | 10 | 10 | 1 | -886.3 | 417 | 0.03286 | 1 | n.s. | 1 | 1 | n.s. | 0.09859 | n.s. |
| V5_NO_S28 | -0.3224 | 21 | 11 | 18 | 387 | 0.9666 | 2.6 | 1 | 0 | 1 | 13 | 10 | 0.6353 | -425.5 | 514 | 0.2374 | 1 | n.s. | 1 | 1 | n.s. | 0.4747 | n.s. |
| V5_NO_S05 | 0.01264 | 22 | 14 | 14 | 244.5 | 0.1638 | 2.29 | 0 | 0 | 1 | 13 | 10 | 0.6353 | -346.5 | 517 | 0.2491 | 0.4915 | n.s. | 1 | 1 | n.s. | 0.4747 | n.s. |
