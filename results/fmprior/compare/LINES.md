# fmprior: zero-shot Chronos-2 with a profile of the first k days, against STID on the full training part

Masked MAE in mph, mean of the 12 steps, every valid target.  Chronos-2 forms are deterministic (one value).
T and sigma_seed: STID under BasicTS on the full training part, 3 seeds (results/fmroute/compare/BUDGET_TEST.json, Nibi).

## Choice of the form on the validation windows (7 days)

| Form | Mean ratio to plain over the cities |
|---|---|
| res | 1.0562 |
| cov | 1.0121 |

**Chosen form: cov.**

## metrla

T = 3.1254, sigma_seed = 0.0049.  Plain Chronos-2 = 3.2189 (+2.99 % against T); stored joint forecast of fmroute = 3.2189 (check R0: |diff| 0.00000).

Clock covariates (0 days): 3.2172 (-0.05 % against plain).

| Days | res | cov | chosen form against plain | chosen form against T | STID on the days | best plain blend of STID and Chronos-2 |
|---|---|---|---|---|---|---|
| 1 | nan | nan | +nan (+nan %) | +nan % | 5.1441 | 3.9234 |
| 3 | 3.4125 | 3.3242 | +0.1053 (+3.27 %) | +6.36 % | 4.7931 | 3.2482 |
| 7 | 3.3970 | 3.2555 | +0.0366 (+1.14 %) | +4.16 % | 3.7863 | 3.2189 |
| 14 | 3.3418 | 3.2488 | +0.0299 (+0.93 %) | +3.95 % | 3.5413 | 3.2263 |
| 30 | 3.2934 | 3.2436 | +0.0247 (+0.77 %) | +3.78 % | 3.3414 | 3.1633 |
| 60 | nan | nan | +nan (+nan %) | +nan % | 3.2202 | 3.1244 |

F-a: plain minus the chosen form at 7 days = -0.0366; 2 sigma_seed = 0.0098; pass: False.
F-b: smallest budget at or below T: None days; pass (30 days or less): False.

## pemsbay

T = 1.5654, sigma_seed = 0.0011.  Plain Chronos-2 = 1.5698 (+0.29 % against T); stored joint forecast of fmroute = 1.5698 (check R0: |diff| 0.00000).

Clock covariates (0 days): 1.5684 (-0.09 % against plain).

| Days | res | cov | chosen form against plain | chosen form against T | STID on the days | best plain blend of STID and Chronos-2 |
|---|---|---|---|---|---|---|
| 1 | nan | nan | +nan (+nan %) | +nan % | 2.4615 | 1.9040 |
| 3 | 1.6233 | 1.6225 | +0.0527 (+3.35 %) | +3.65 % | 2.1261 | 1.5791 |
| 7 | 1.6344 | 1.5798 | +0.0099 (+0.63 %) | +0.92 % | 2.0245 | 1.5822 |
| 14 | 1.6179 | 1.5796 | +0.0098 (+0.62 %) | +0.91 % | 1.8709 | 1.5899 |
| 30 | 1.6028 | 1.5765 | +0.0067 (+0.43 %) | +0.71 % | 1.7644 | 1.5769 |
| 60 | nan | nan | +nan (+nan %) | +nan % | 1.6944 | 1.5536 |

F-a: plain minus the chosen form at 7 days = -0.0099; 2 sigma_seed = 0.0022; pass: False.
F-b: smallest budget at or below T: None days; pass (30 days or less): False.

## Lines

- R0: pass (2 of 2 cities)
- F-a: fail (0 of 2 cities)
- F-b: fail (0 of 2 cities)
