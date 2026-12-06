# localfit: the bars on the standard test split

Masked MAE in the raw unit (flow), every valid target of the last 20 % of the record, 12 steps in and 12 out.
R: the best published row of [cini2023taming] per budget (5 runs).  C: zero-shot Chronos-2, joint group, context of one week.
T: STID on the full training part (5 seeds, stored runs of inputlength).  STID on b days: the first b days of the record,
early stop on the last fifth of the budget; mean and standard deviation over the seeds.

## pems04

| Row | Days of training data at the city | Test MAE | Against T |
|---|---|---|---|
| T, STID on the full training part | 35.4, and the validation part | 18.443 ± 0.040 | |
| C, Chronos-2, zero-shot | 0 | 18.545 | +0.55 % |
| R, reference, published, 2 weeks | 2 weeks, and one week for validation | 19.70 ± 0.06 | +6.82 % |
| R, reference, published, 1 week | 1 week, and one week for validation | 19.96 ± 0.11 | +8.23 % |
| R, reference, published, 3 days | 3 days, and one week for validation | 20.62 ± 0.09 | +11.81 % |
| R, reference, published, 1 day | 1 day, and one week for validation | 21.28 ± 0.06 | +15.38 % |
| STID on 1 days (3 seeds) | 1 | 43.418 ± 14.144 | +135.42 % |
| STID on 3 days (3 seeds) | 3 | 27.627 ± 0.581 | +49.80 % |
| STID on 7 days (3 seeds) | 7 | 23.475 ± 0.359 | +27.29 % |
| STID on 14 days (3 seeds) | 14 | 19.927 ± 0.039 | +8.05 % |
| STID on 28 days (3 seeds) | 28 | 18.836 ± 0.037 | +2.13 % |

Line A at pems04: R at 2 weeks is 19.70, C is 18.545: **behind the frozen model**.
Line B at pems04: C is +0.55 % against T: **no room**.

## pems08

| Row | Days of training data at the city | Test MAE | Against T |
|---|---|---|---|
| T, STID on the full training part | 37.2, and the validation part | 14.200 ± 0.021 | |
| C, Chronos-2, zero-shot | 0 | 14.594 | +2.78 % |
| R, reference, published, 2 weeks | 2 weeks, and one week for validation | 15.21 ± 0.03 | +7.11 % |
| R, reference, published, 1 week | 1 week, and one week for validation | 15.27 ± 0.06 | +7.54 % |
| R, reference, published, 3 days | 3 days, and one week for validation | 15.70 ± 0.06 | +10.56 % |
| R, reference, published, 1 day | 1 day, and one week for validation | 16.19 ± 0.12 | +14.01 % |
| STID on 1 days (3 seeds) | 1 | 30.506 ± 0.432 | +114.83 % |
| STID on 3 days (3 seeds) | 3 | 22.909 ± 2.111 | +61.33 % |
| STID on 7 days (3 seeds) | 7 | 18.947 ± 0.448 | +33.43 % |
| STID on 14 days (3 seeds) | 14 | 16.328 ± 0.021 | +14.99 % |
| STID on 28 days (3 seeds) | 28 | 15.176 ± 0.052 | +6.87 % |
| Frozen weights of the oracle, clustering regulariser: STID on the full training part (3 seeds) | 37.2 | 14.168 ± 0.006 | -0.23 % |
| Oracle, clustering regulariser: the embedding table alone on 1 days (3 seeds) | 1 | 17.093 ± 0.235 | +20.37 % |
| Oracle, clustering regulariser: the embedding table alone on 3 days (3 seeds) | 3 | 16.193 ± 0.102 | +14.04 % |
| Oracle, clustering regulariser: the embedding table alone on 7 days (3 seeds) | 7 | 15.653 ± 0.119 | +10.23 % |
| Oracle, clustering regulariser: the embedding table alone on 14 days (3 seeds) | 14 | 15.111 ± 0.177 | +6.41 % |
| Oracle, clustering regulariser: the embedding table alone on 28 days (3 seeds) | 28 | 14.639 ± 0.103 | +3.09 % |
| Frozen weights of the oracle, no regulariser: STID on the full training part (3 seeds) | 37.2 | 14.210 ± 0.029 | +0.07 % |
| Oracle, no regulariser: the embedding table alone on 1 days (3 seeds) | 1 | 17.319 ± 0.399 | +21.96 % |
| Oracle, no regulariser: the embedding table alone on 3 days (3 seeds) | 3 | 16.387 ± 0.042 | +15.40 % |
| Oracle, no regulariser: the embedding table alone on 7 days (3 seeds) | 7 | 15.808 ± 0.159 | +11.32 % |
| Oracle, no regulariser: the embedding table alone on 14 days (3 seeds) | 14 | 15.120 ± 0.138 | +6.48 % |
| Oracle, no regulariser: the embedding table alone on 28 days (3 seeds) | 28 | 14.616 ± 0.063 | +2.93 % |
| Oracle, no regulariser: the embedding table alone on 35 days (3 seeds) | 35 | 14.371 ± 0.015 | +1.21 % |
| Shared weights of other cities, variational regulariser with 0.01 KL: a table of zeros, no fit (3 seeds) | 0 | 20.900 ± 0.042 | +47.19 % |
| Shared weights of other cities, variational regulariser with 0.01 KL: the embedding table alone on 1 days (3 seeds) | 1 | 19.481 ± 0.096 | +37.19 % |
| Shared weights of other cities, variational regulariser with 0.01 KL: the embedding table alone on 3 days (3 seeds) | 3 | 18.965 ± 0.150 | +33.55 % |
| Shared weights of other cities, variational regulariser with 0.01 KL: the embedding table alone on 7 days (3 seeds) | 7 | 18.369 ± 0.047 | +29.36 % |
| Shared weights of other cities, variational regulariser with 0.01 KL: the embedding table alone on 14 days (3 seeds) | 14 | 17.976 ± 0.042 | +26.59 % |
| Shared weights of other cities, variational regulariser with 0.01 KL: the embedding table alone on 28 days (3 seeds) | 28 | 17.748 ± 0.039 | +24.99 % |
| Frozen weights of the oracle, variational regulariser: STID on the full training part (3 seeds) | 37.2 | 14.406 ± 0.028 | +1.45 % |
| Oracle, variational regulariser: the embedding table alone on 1 days (3 seeds) | 1 | 15.084 ± 0.062 | +6.22 % |
| Oracle, variational regulariser: the embedding table alone on 3 days (3 seeds) | 3 | 14.848 ± 0.032 | +4.56 % |
| Oracle, variational regulariser: the embedding table alone on 7 days (3 seeds) | 7 | 14.809 ± 0.032 | +4.29 % |
| Oracle, variational regulariser: the embedding table alone on 14 days (3 seeds) | 14 | 14.611 ± 0.037 | +2.90 % |
| Oracle, variational regulariser: the embedding table alone on 28 days (3 seeds) | 28 | 14.467 ± 0.030 | +1.88 % |
| Frozen weights of the oracle, variational regulariser with 0.01 KL: STID on the full training part (3 seeds) | 37.2 | 14.255 ± 0.006 | +0.39 % |
| Oracle, variational regulariser with 0.01 KL: the embedding table alone on 1 days (3 seeds) | 1 | 15.058 ± 0.024 | +6.05 % |
| Oracle, variational regulariser with 0.01 KL: the embedding table alone on 3 days (3 seeds) | 3 | 14.779 ± 0.012 | +4.08 % |
| Oracle, variational regulariser with 0.01 KL: the embedding table alone on 7 days (3 seeds) | 7 | 14.718 ± 0.017 | +3.65 % |
| Oracle, variational regulariser with 0.01 KL: the embedding table alone on 14 days (3 seeds) | 14 | 14.507 ± 0.007 | +2.16 % |
| Oracle, variational regulariser with 0.01 KL: the embedding table alone on 28 days (3 seeds) | 28 | 14.349 ± 0.004 | +1.05 % |

Line M at pems08: the fit on shared weights of other cities at 14 days or less against C (14.594) and against STID on the same days: **stop**.

Line O at pems08, regulariser clu: the oracle at 14 days or less against C (14.594): **no case**.

Line O at pems08, regulariser none: the oracle at 14 days or less against C (14.594): **no case**.

Line O at pems08, regulariser var: the oracle at 14 days or less against C (14.594): **no case**.

Line O at pems08, regulariser varlow: the oracle at 14 days or less against C (14.594): **case**.

Line A at pems08: R at 2 weeks is 15.21, C is 14.594: **behind the frozen model**.
Line B at pems08: C is +2.78 % against T: **room**.
