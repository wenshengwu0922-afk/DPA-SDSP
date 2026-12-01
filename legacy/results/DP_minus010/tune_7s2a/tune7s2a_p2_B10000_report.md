# tune7s2a_p2_B10000  analysis

- runs file: `tune7s2a_p2_B10000_runs.csv`
- response: RPD = (BKS - F)/BKS x 100, BKS = 373.789922; alpha = 0.05
- configs = 27, runs = 270, runs per config: min 10 / max 10

## Ranking (top 10)

|  | Row | Mean | STD | FailLT371 | T2Hits | MeanConvCall | A2Share | gamma | lr | eps0 | eps_min | eps_horizon | hidden | replay | target_sync | batch | kappa | p_ls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 25 | 373.8 | 0.04177 | 0 | 8 | 7820 | 0.1436 | 0.9 | 0.003 | 0.5 | 0.1 | 200 | 128 | 5000 | 100 | 64 | 0 | 0.75 |
| 2 | 1 | 373.7 | 0.04223 | 0 | 8 | 6788 | 0.1302 | 0 | 0.0003 | 0.5 | 0.01 | 50 | 32 | 2000 | 100 | 16 | 0 | 0.5 |
| 3 | 6 | 373.7 | 0.06116 | 0 | 7 | 7358 | 0.1366 | 0 | 0.001 | 1 | 0.1 | 100 | 32 | 2000 | 100 | 64 | 0.1 | 1 |
| 4 | 24 | 373.7 | 0.06622 | 0 | 7 | 6795 | 0.3116 | 0.9 | 0.001 | 1 | 0.05 | 50 | 32 | 2e+04 | 1000 | 64 | 0 | 0.75 |
| 5 | 14 | 373.7 | 0.06299 | 0 | 7 | 6820 | 0.1749 | 0.5 | 0.001 | 0.75 | 0.1 | 50 | 128 | 2000 | 1000 | 16 | 0.1 | 0.75 |
| 6 | 17 | 373.7 | 0.07013 | 0 | 6 | 6766 | 0.1776 | 0.5 | 0.003 | 0.75 | 0.1 | 50 | 32 | 5000 | 500 | 32 | 0 | 1 |
| 7 | 12 | 373.7 | 0.06329 | 0 | 6 | 6339 | 0.08212 | 0.5 | 0.0003 | 1 | 0.01 | 200 | 128 | 2000 | 1000 | 32 | 0 | 1 |
| 8 | 7 | 373.7 | 0.06839 | 0 | 5 | 7494 | 0.1278 | 0 | 0.003 | 0.5 | 0.01 | 50 | 128 | 2e+04 | 500 | 64 | 0.1 | 1 |
| 9 | 20 | 373.1 | 2.153 | 1 | 9 | 7905 | 0.1656 | 0.9 | 0.0003 | 0.75 | 0.01 | 100 | 64 | 2000 | 500 | 64 | 0 | 0.75 |
| 10 | 19 | 373.1 | 2.104 | 1 | 6 | 6863 | 0.1794 | 0.9 | 0.0003 | 0.5 | 0.1 | 200 | 32 | 2e+04 | 1000 | 16 | 0.5 | 1 |

Rank 1 = `pc0.5_pm0.9_tk5_ds2_dd1_ka0_g0.9_lr0.003_b64_rp5000_ts100_h128_e00.5_em0.1_eh200_pls0.75_rm0` (Row 25); configs tied on Mean with Rank 1: 1
pooled run SD = 4.2184;  SE of a difference of two config means = 1.8865
configs within 2 SE of Rank 1: 25  (these are statistically indistinguishable from Rank 1)

## ANOVA on RPD

model: `RPD ~ C(gamma) + C(lr) + C(eps0) + C(eps_min) + C(eps_horizon) + C(hidden) + C(replay) + C(target_sync) + C(batch) + C(kappa) + C(p_ls) + C(gamma):C(lr)`  (R^2 = 0.1293, adj R^2 = 0.0361)

|  | df | sum_sq | MS | F | PR(>F) | partial_eta2 | contrib_% | sig |
|---|---|---|---|---|---|---|---|---|
| gamma | 2 | 1.26 | 0.6302 | 0.4948 | 0.6103 | 0.004056 | -0.362 |  |
| lr | 2 | 0.7858 | 0.3929 | 0.3085 | 0.7348 | 0.002533 | -0.4956 |  |
| eps0 | 2 | 0.9755 | 0.4877 | 0.3829 | 0.6823 | 0.003142 | -0.4422 |  |
| eps_min | 2 | 7.585 | 3.793 | 2.978 | 0.05276 | 0.02392 | 1.417 |  |
| eps_horizon | 2 | 4.231 | 2.115 | 1.661 | 0.1921 | 0.01349 | 0.4736 |  |
| hidden | 2 | 2.805 | 1.402 | 1.101 | 0.3341 | 0.008982 | 0.0725 |  |
| replay | 2 | 4.2 | 2.1 | 1.649 | 0.1944 | 0.01339 | 0.4651 |  |
| target_sync | 2 | 1.251 | 0.6253 | 0.491 | 0.6126 | 0.004025 | -0.3648 |  |
| batch | 2 | 0.3405 | 0.1703 | 0.1337 | 0.8749 | 0.001099 | -0.6208 |  |
| kappa | 2 | 1.205 | 0.6026 | 0.4732 | 0.6236 | 0.003879 | -0.3775 |  |
| p_ls | 2 | 18.86 | 9.431 | 7.405 | 0.0007555 | 0.05745 | 4.59 | *** |
| gamma x lr | 4 | 2.453 | 0.6132 | 0.4815 | 0.7493 | 0.007863 | -0.7432 |  |
| Residual | 243 | 309.5 | 1.274 |  |  |  | 96.39 |  |

contrib_% = (SS - df*MSE)/SST x 100 (Taguchi percent contribution); a negative value means the term is below the noise level (treat as 0 / pooled).

residuals: skew = 2.217, excess kurtosis = 4.890  (RPD is bounded at 0, so a right-skew is expected; with this many replicates the F-test is robust, Kruskal-Wallis below is the non-parametric check)

## Kruskal-Wallis per factor (non-parametric check)

|  | H | p | sig |
|---|---|---|---|
| gamma | 0.2838 | 0.8677 |  |
| lr | 0.1247 | 0.9396 |  |
| eps0 | 0.7534 | 0.6861 |  |
| eps_min | 6.132 | 0.0466 | * |
| eps_horizon | 0.6648 | 0.7172 |  |
| hidden | 2.332 | 0.3116 |  |
| replay | 2.109 | 0.3484 |  |
| target_sync | 1.2 | 0.5488 |  |
| batch | 0.4547 | 0.7966 |  |
| kappa | 2.901 | 0.2345 |  |
| p_ls | 15.03 | 0.0005441 | *** |

## Tukey HSD (significant main effects only)

- **p_ls**: best level = 1; not different from best: 1, 0.75

- Rank 1 p_ls = 0.75: in the best Tukey group

## Taguchi S/N (larger-the-better on F)

|  | best level (S/N) | delta S/N | Rank 1 level | S/N rank |
|---|---|---|---|---|
| p_ls | 1 | 0.05348 | 0.75 | 1 |
| eps_min | 0.01 | 0.03381 | 0.1 | 2 |
| replay | 2000 | 0.02811 | 5000 | 3 |
| eps_horizon | 50 | 0.02755 | 200 | 4 |
| hidden | 32 | 0.02096 | 128 | 5 |
| target_sync | 100 | 0.01479 | 100 | 6 |
| gamma | 0.9 | 0.01456 | 0.9 | 7 |
| kappa | 0 | 0.01322 | 0 | 8 |
| eps0 | 0.5 | 0.01265 | 0.5 | 9 |
| lr | 0.003 | 0.01159 | 0.003 | 10 |
| batch | 64 | 0.00808 | 64 | 11 |

S/N-optimal combination differs from Rank 1 (it is a predicted point, usually not one of the 27 rows). Rank 1 is kept as decided; the S/N table is reported for discussion only.

## Files

- tune7s2a_p2_B10000_anova.csv
- tune7s2a_p2_B10000_design.csv
- tune7s2a_p2_B10000_levelmeans.csv
- tune7s2a_p2_B10000_main_effects.png
- tune7s2a_p2_B10000_qq.png
- tune7s2a_p2_B10000_ranked.csv
- tune7s2a_p2_B10000_sn.csv
- tune7s2a_p2_B10000_sn_effects.png
- tune7s2a_p2_B10000_tukey.csv
