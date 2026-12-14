Ablation tests: full AURORA vs variant, Wilcoxon paired over (seed, trace); rank_biserial < 0 means full AURORA is lower.

| variant            | workload   | metric             |       full |   variant_mean |   p_wilcoxon |   rank_biserial |
|:-------------------|:-----------|:-------------------|-----------:|---------------:|-------------:|----------------:|
| w/o forecaster     | W3         | cum_cost           | 92.29      |     94.06      |    0.000243  |        -0.6659  |
| w/o forecaster     | W3         | switches_per_1k    |  0.6597    |      0.6597    |    0.9228    |        -0.02174 |
| w/o forecaster     | W4         | cum_cost           | 98.36      |     99.06      |    0.03157   |        -0.4054  |
| w/o forecaster     | W4         | frac_risk_over_max |  0.0008333 |      0.0009028 |    0.5887    |        -0.2381  |
| w/o switching cost | W3         | cum_cost           | 92.29      |     94.43      |    0.03302   |        -0.3776  |
| w/o switching cost | W3         | switches_per_1k    |  0.6597    |     40.17      |    9.017e-05 |        -0.7312  |
| w/o switching cost | W4         | cum_cost           | 98.36      |    100.1       |    0.03736   |        -0.3688  |
| w/o switching cost | W4         | frac_risk_over_max |  0.0008333 |      0.0006944 |    0.1025    |         1       |
| w/o shield         | W3         | cum_cost           | 92.29      |     92.2       |    0.2959    |         0.2086  |
| w/o shield         | W3         | switches_per_1k    |  0.6597    |      0.2778    |    0.04771   |         0.4092  |
| w/o shield         | W4         | cum_cost           | 98.36      |     98.28      |    0.4255    |         0.1429  |
| w/o shield         | W4         | frac_risk_over_max |  0.0008333 |      0.001215  |    0.5961    |        -0.2381  |
| PPO learner        | W3         | cum_cost           | 92.29      |     93.48      |    0.007925  |        -0.5379  |
| PPO learner        | W3         | switches_per_1k    |  0.6597    |      0         |    7.996e-05 |         1       |
| PPO learner        | W4         | cum_cost           | 98.36      |     99.16      |    0.09557   |        -0.3024  |
| PPO learner        | W4         | frac_risk_over_max |  0.0008333 |      0.0009028 |    0.5887    |        -0.2381  |
