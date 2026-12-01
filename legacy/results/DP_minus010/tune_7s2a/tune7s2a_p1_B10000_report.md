# tune7s2a_p1_B10000  analysis

- runs file: `tune7s2a_p1_B10000_runs.csv`
- response: RPD = (BKS - F)/BKS x 100, BKS = 373.789922; alpha = 0.05
- configs = 1680, runs = 16800, runs per config: min 10 / max 10

## Ranking (top 10)

|  | Row | Mean | STD | FailLT371 | T2Hits | MeanConvCall | A2Share | pc | pm | tour_k | delta_s | dedupe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 274 | 373.8 | 0.02787 | 0 | 10 | 7878 | 0.1381 | 0.5 | 0.9 | 5 | 2 | 1 |
| 2 | 800 | 373.8 | 0.01937 | 0 | 10 | 5585 | 0.1389 | 0.7 | 0.7 | 5 | 8 | 1 |
| 3 | 520 | 373.8 | 0.03861 | 0 | 9 | 6888 | 0.1345 | 0.6 | 0.7 | 5 | 8 | 1 |
| 4 | 1548 | 373.8 | 0.01631 | 0 | 10 | 6851 | 0.1349 | 1 | 0.3 | 4 | 5 | 1 |
| 5 | 798 | 373.8 | 0.04899 | 0 | 9 | 6295 | 0.1355 | 0.7 | 0.7 | 5 | 5 | 1 |
| 6 | 1493 | 373.8 | 0.01649 | 0 | 10 | 6052 | 0.1443 | 1 | 0.2 | 3 | 2 | 0 |
| 7 | 1414 | 373.8 | 0.01479 | 0 | 10 | 6267 | 0.1384 | 1 | 0.05 | 3 | 2 | 1 |
| 8 | 158 | 373.8 | 0.01479 | 0 | 10 | 7163 | 0.1428 | 0.5 | 0.3 | 5 | 5 | 1 |
| 9 | 179 | 373.8 | 0.04651 | 0 | 8 | 6105 | 0.1379 | 0.5 | 0.5 | 3 | 8 | 0 |
| 10 | 989 | 373.8 | 0.04651 | 0 | 8 | 7014 | 0.1384 | 0.8 | 0.3 | 4 | 8 | 0 |

Rank 1 = `pc0.5_pm0.9_tk5_ds2_dd1_ka0.1_g0.5_lr0.001_b32_rp5000_ts500_h64_e01_em0.05_eh100_pls1_rm0` (Row 274); configs tied on Mean with Rank 1: 1
pooled run SD = 2.9491;  SE of a difference of two config means = 1.3189
configs within 2 SE of Rank 1: 1602  (these are statistically indistinguishable from Rank 1)

## ANOVA on RPD

model: `RPD ~ C(pc) + C(pm) + C(tour_k) + C(delta_s) + C(dedupe) + C(pc):C(pm) + C(pc):C(tour_k) + C(pc):C(delta_s) + C(pc):C(dedupe) + C(pm):C(tour_k) + C(pm):C(delta_s) + C(pm):C(dedupe) + C(tour_k):C(delta_s) + C(tour_k):C(dedupe) + C(delta_s):C(dedupe)`  (R^2 = 0.0168, adj R^2 = 0.0076)

|  | df | sum_sq | MS | F | PR(>F) | partial_eta2 | contrib_% | sig |
|---|---|---|---|---|---|---|---|---|
| pc | 5 | 4.324 | 0.8648 | 1.39 | 0.2245 | 0.0004174 | 0.01151 |  |
| pm | 6 | 2.587 | 0.4312 | 0.6929 | 0.6554 | 0.0002497 | -0.01089 |  |
| tour_k | 3 | 25.41 | 8.472 | 13.61 | 7.231e-09 | 0.002448 | 0.2236 | *** |
| delta_s | 4 | 5.039 | 1.26 | 2.024 | 0.08811 | 0.0004863 | 0.02421 |  |
| dedupe | 1 | 33.45 | 33.45 | 53.76 | 2.375e-13 | 0.00322 | 0.3117 | *** |
| pc x pm | 30 | 26.81 | 0.8937 | 1.436 | 0.05781 | 0.002582 | 0.0773 |  |
| pc x tour_k | 15 | 12.2 | 0.8134 | 1.307 | 0.1876 | 0.001177 | 0.02723 |  |
| pc x delta_s | 20 | 16.15 | 0.8076 | 1.298 | 0.1674 | 0.001557 | 0.0352 |  |
| pc x dedupe | 5 | 2.931 | 0.5862 | 0.9421 | 0.4523 | 0.0002829 | -0.001711 |  |
| pm x tour_k | 18 | 6.886 | 0.3826 | 0.6148 | 0.8915 | 0.0006645 | -0.04096 |  |
| pm x delta_s | 24 | 12.11 | 0.5044 | 0.8107 | 0.7272 | 0.001168 | -0.02684 |  |
| pm x dedupe | 6 | 3.882 | 0.6471 | 1.04 | 0.397 | 0.0003747 | 0.001413 |  |
| tour_k x delta_s | 12 | 9.398 | 0.7832 | 1.259 | 0.236 | 0.0009066 | 0.01833 |  |
| tour_k x dedupe | 3 | 13.62 | 4.54 | 7.297 | 6.922e-05 | 0.001314 | 0.1116 | *** |
| delta_s x dedupe | 4 | 2.308 | 0.577 | 0.9272 | 0.4469 | 0.0002228 | -0.00172 |  |
| Residual | 1.664e+04 | 1.036e+04 | 0.6223 |  |  |  | 99.24 |  |

contrib_% = (SS - df*MSE)/SST x 100 (Taguchi percent contribution); a negative value means the term is below the noise level (treat as 0 / pooled).

residuals: skew = 4.881, excess kurtosis = 22.867  (RPD is bounded at 0, so a right-skew is expected; with this many replicates the F-test is robust, Kruskal-Wallis below is the non-parametric check)

## Kruskal-Wallis per factor (non-parametric check)

|  | H | p | sig |
|---|---|---|---|
| pc | 64.02 | 1.788e-12 | *** |
| pm | 289.3 | 1.621e-59 | *** |
| tour_k | 50.34 | 6.768e-11 | *** |
| delta_s | 55.31 | 2.801e-11 | *** |
| dedupe | 174.7 | 6.817e-40 | *** |

## Tukey HSD (significant main effects only)

- **tour_k**: best level = 2; not different from best: 2, 3, 4
- **dedupe**: best level = 1; not different from best: 1

- Rank 1 tour_k = 5: **NOT in the best Tukey group**
- Rank 1 dedupe = 1: in the best Tukey group

strongest interaction: tour_k x dedupe (p = 6.92e-05) -> `tune7s2a_p1_B10000_interaction_tour_k_dedupe.png`

## Files

- tune7s2a_p1_B10000_anova.csv
- tune7s2a_p1_B10000_console.log
- tune7s2a_p1_B10000_design.csv
- tune7s2a_p1_B10000_interaction_tour_k_dedupe.png
- tune7s2a_p1_B10000_levelmeans.csv
- tune7s2a_p1_B10000_main_effects.png
- tune7s2a_p1_B10000_qq.png
- tune7s2a_p1_B10000_ranked.csv
- tune7s2a_p1_B10000_stderr.log
- tune7s2a_p1_B10000_tukey.csv
