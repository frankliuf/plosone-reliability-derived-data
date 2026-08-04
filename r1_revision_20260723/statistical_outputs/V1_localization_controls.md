# V1 voxel-level localization controls

|   site | analysis                |       value | detail                                                                              |
|-------:|:------------------------|------------:|:------------------------------------------------------------------------------------|
|      1 | AUPRC_random            | 0.0767743   | error prevalence baseline (mean over cases)                                         |
|      1 | AUPRC_entropy           | 0.228083    | mean ± sd = 0.228 ± 0.088 (n=511 cases)                                             |
|      1 | AUPRC_1-maxprob         | 0.224317    | mean ± sd = 0.224 ± 0.088 (n=511 cases)                                             |
|      1 | AUPRC_margin            | 0.222358    | mean ± sd = 0.222 ± 0.088 (n=511 cases)                                             |
|      1 | AUPRC_boundary_distance | 0.081184    | mean ± sd = 0.081 ± 0.060 (n=511 cases)                                             |
|      1 | permutation_p_median    | 0           | median per-case permutation p (B=200); share p<0.05: 1.00                           |
|      1 | distance_matched        | 2.02223e-85 | error share: high-entropy 0.619 vs distance-matched 0.075 (Wilcoxon p, n=511 cases) |
|     18 | AUPRC_random            | 0.110968    | error prevalence baseline (mean over cases)                                         |
|     18 | AUPRC_entropy           | 0.31721     | mean ± sd = 0.317 ± 0.107 (n=382 cases)                                             |
|     18 | AUPRC_1-maxprob         | 0.308536    | mean ± sd = 0.309 ± 0.109 (n=382 cases)                                             |
|     18 | AUPRC_margin            | 0.304647    | mean ± sd = 0.305 ± 0.110 (n=382 cases)                                             |
|     18 | AUPRC_boundary_distance | 0.129825    | mean ± sd = 0.130 ± 0.083 (n=382 cases)                                             |
|     18 | permutation_p_median    | 0           | median per-case permutation p (B=200); share p<0.05: 0.99                           |
|     18 | distance_matched        | 5.06334e-64 | error share: high-entropy 0.625 vs distance-matched 0.091 (Wilcoxon p, n=382 cases) |
|     20 | AUPRC_random            | 0.0425135   | error prevalence baseline (mean over cases)                                         |
|     20 | AUPRC_entropy           | 0.198379    | mean ± sd = 0.198 ± 0.064 (n=33 cases)                                              |
|     20 | AUPRC_1-maxprob         | 0.18593     | mean ± sd = 0.186 ± 0.063 (n=33 cases)                                              |
|     20 | AUPRC_margin            | 0.180916    | mean ± sd = 0.181 ± 0.063 (n=33 cases)                                              |
|     20 | AUPRC_boundary_distance | 0.0475811   | mean ± sd = 0.048 ± 0.030 (n=33 cases)                                              |
|     20 | permutation_p_median    | 0           | median per-case permutation p (B=200); share p<0.05: 1.00                           |
|     20 | distance_matched        | 2.32831e-10 | error share: high-entropy 0.711 vs distance-matched 0.054 (Wilcoxon p, n=33 cases)  |
