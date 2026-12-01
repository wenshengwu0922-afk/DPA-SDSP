# tune7s2a_p2_B10000_rm1  analysis

- runs file: `tune7s2a_p2_B10000_rm1_runs.csv`
- response: RPD = (BKS - F)/BKS x 100, BKS = 373.789922; alpha = 0.05
- configs = 27, runs = 270, runs per config: min 10 / max 10

## Ranking (top 10)

|  | Row | Mean | STD | FailLT371 | T2Hits | MeanConvCall | A2Share | gamma | lr | eps0 | eps_min | eps_horizon | hidden | replay | target_sync | batch | kappa | p_ls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 13 | 373.8 | 0.03775 | 0 | 9 | 7196 | 0.2105 | 0.5 | 0.001 | 0.5 | 0.05 | 100 | 64 | 2e+04 | 100 | 32 | 0 | 1 |
| 2 | 23 | 373.8 | 0.03515 | 0 | 9 | 7608 | 0.3917 | 0.9 | 0.001 | 0.75 | 0.01 | 100 | 128 | 5000 | 100 | 16 | 0.5 | 1 |
| 3 | 27 | 373.7 | 0.03672 | 0 | 9 | 7284 | 0.3859 | 0.9 | 0.003 | 1 | 0.05 | 50 | 64 | 2000 | 500 | 16 | 0.5 | 1 |
| 4 | 17 | 373.7 | 0.05297 | 0 | 7 | 6174 | 0.2818 | 0.5 | 0.003 | 0.75 | 0.1 | 50 | 32 | 5000 | 500 | 32 | 0 | 1 |
| 5 | 11 | 373.7 | 0.06136 | 0 | 8 | 6395 | 0.2895 | 0.5 | 0.0003 | 0.75 | 0.1 | 50 | 64 | 2e+04 | 100 | 64 | 0.5 | 0.5 |
| 6 | 2 | 373.7 | 0.04426 | 0 | 8 | 7705 | 0.172 | 0 | 0.0003 | 0.75 | 0.05 | 200 | 64 | 5000 | 1000 | 64 | 0.1 | 1 |
| 7 | 20 | 373.7 | 0.074 | 0 | 7 | 6198 | 0.3428 | 0.9 | 0.0003 | 0.75 | 0.01 | 100 | 64 | 2000 | 500 | 64 | 0 | 0.75 |
| 8 | 7 | 373.7 | 0.074 | 0 | 7 | 6745 | 0.2121 | 0 | 0.003 | 0.5 | 0.01 | 50 | 128 | 2e+04 | 500 | 64 | 0.1 | 1 |
| 9 | 6 | 373.7 | 0.0484 | 0 | 7 | 6962 | 0.2238 | 0 | 0.001 | 1 | 0.1 | 100 | 32 | 2000 | 100 | 64 | 0.1 | 1 |
| 10 | 25 | 373.7 | 0.04765 | 0 | 7 | 8319 | 0.3419 | 0.9 | 0.003 | 0.5 | 0.1 | 200 | 128 | 5000 | 100 | 64 | 0 | 0.75 |

Rank 1 = `pc0.5_pm0.9_tk5_ds2_dd1_ka0_g0.5_lr0.001_b32_rp20000_ts100_h64_e00.5_em0.05_eh100_pls1_rm1` (Row 13); configs tied on Mean with Rank 1: 1
pooled run SD = 2.4542;  SE of a difference of two config means = 1.0976
configs within 2 SE of Rank 1: 27  (these are statistically indistinguishable from Rank 1)

## ANOVA on RPD

model: `RPD ~ C(gamma) + C(lr) + C(eps0) + C(eps_min) + C(eps_horizon) + C(hidden) + C(replay) + C(target_sync) + C(batch) + C(kappa) + C(p_ls) + C(gamma):C(lr)`  (R^2 = 0.0768, adj R^2 = -0.0220)

|  | df | sum_sq | MS | F | PR(>F) | partial_eta2 | contrib_% | sig |
|---|---|---|---|---|---|---|---|---|
| gamma | 2 | 1.045 | 0.5227 | 1.213 | 0.2992 | 0.009881 | 0.1615 |  |
| lr | 2 | 0.2273 | 0.1137 | 0.2637 | 0.7685 | 0.002165 | -0.5595 |  |
| eps0 | 2 | 0.6832 | 0.3416 | 0.7924 | 0.4539 | 0.00648 | -0.1577 |  |
| eps_min | 2 | 0.4237 | 0.2118 | 0.4914 | 0.6124 | 0.004028 | -0.3865 |  |
| eps_horizon | 2 | 0.6889 | 0.3444 | 0.799 | 0.451 | 0.006533 | -0.1528 |  |
| hidden | 2 | 1.035 | 0.5174 | 1.2 | 0.3029 | 0.009782 | 0.1522 |  |
| replay | 2 | 0.03536 | 0.01768 | 0.04101 | 0.9598 | 0.0003374 | -0.7287 |  |
| target_sync | 2 | 0.0352 | 0.0176 | 0.04083 | 0.96 | 0.0003359 | -0.7288 |  |
| batch | 2 | 2.707 | 1.353 | 3.139 | 0.04508 | 0.02519 | 1.626 | * |
| kappa | 2 | 0.2123 | 0.1062 | 0.2463 | 0.7819 | 0.002023 | -0.5727 |  |
| p_ls | 2 | 0.7039 | 0.3519 | 0.8164 | 0.4432 | 0.006674 | -0.1395 |  |
| gamma x lr | 4 | 0.912 | 0.228 | 0.5289 | 0.7146 | 0.008631 | -0.716 |  |
| Residual | 243 | 104.8 | 0.4311 |  |  |  | 102.2 |  |

contrib_% = (SS - df*MSE)/SST x 100 (Taguchi percent contribution); a negative value means the term is below the noise level (treat as 0 / pooled).

residuals: skew = 5.405, excess kurtosis = 30.663  (RPD is bounded at 0, so a right-skew is expected; with this many replicates the F-test is robust, Kruskal-Wallis below is the non-parametric check)

## Kruskal-Wallis per factor (non-parametric check)

|  | H | p | sig |
|---|---|---|---|
| gamma | 0.1669 | 0.9199 |  |
| lr | 0.5233 | 0.7698 |  |
| eps0 | 5.699 | 0.05788 |  |
| eps_min | 1.445 | 0.4855 |  |
| eps_horizon | 2.292 | 0.3178 |  |
| hidden | 0.326 | 0.8496 |  |
| replay | 0.65 | 0.7225 |  |
| target_sync | 7.44 | 0.02424 | * |
| batch | 2.902 | 0.2343 |  |
| kappa | 2.104 | 0.3493 |  |
| p_ls | 8.039 | 0.01796 | * |

## Tukey HSD (significant main effects only)

- **batch**: best level = 64; not different from best: 64, 16

- Rank 1 batch = 32: **NOT in the best Tukey group**

## Taguchi S/N (larger-the-better on F)

|  | best level (S/N) | delta S/N | Rank 1 level | S/N rank |
|---|---|---|---|---|
| batch | 64 | 0.02216 | 32 | 1 |
| gamma | 0.9 | 0.01317 | 0.5 | 2 |
| hidden | 32 | 0.01312 | 64 | 3 |
| p_ls | 1 | 0.01144 | 1 | 4 |
| eps_horizon | 100 | 0.01128 | 100 | 5 |
| eps0 | 0.5 | 0.01119 | 0.5 | 6 |
| eps_min | 0.1 | 0.00856 | 0.05 | 7 |
| lr | 0.003 | 0.00646 | 0.001 | 8 |
| kappa | 0.1 | 0.00625 | 0 | 9 |
| target_sync | 500 | 0.00235 | 100 | 10 |
| replay | 5000 | 0.00218 | 20000 | 11 |

S/N-optimal combination differs from Rank 1 (it is a predicted point, usually not one of the 27 rows). Rank 1 is kept as decided; the S/N table is reported for discussion only.

## Files

- tune7s2a_p2_B10000_rm1_anova.csv
- tune7s2a_p2_B10000_rm1_design.csv
- tune7s2a_p2_B10000_rm1_levelmeans.csv
- tune7s2a_p2_B10000_rm1_main_effects.png
- tune7s2a_p2_B10000_rm1_qq.png
- tune7s2a_p2_B10000_rm1_ranked.csv
- tune7s2a_p2_B10000_rm1_sn.csv
- tune7s2a_p2_B10000_rm1_sn_effects.png
- tune7s2a_p2_B10000_rm1_tukey.csv
