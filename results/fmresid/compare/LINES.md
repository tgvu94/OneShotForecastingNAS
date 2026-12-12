# fmresid: STID on the first k days on top of zero-shot Chronos-2, against STID on the full training part

Masked MAE in mph, mean of the 12 steps, every valid target, on the common test windows of pilot.fmroute.  A value is the
mean ± the standard deviation (ddof = 1) over the seeds.  T, sigma_seed, STID on k days and the plain blends:
results/fmroute/compare/BUDGET_TEST.json (Nibi).  The forecasts: Trillium (the root of each city).

## metrla

T = 3.1254, sigma_seed = 0.0049.  Chronos-2 of this root = 3.2189; stored joint forecast = 3.2189; max |diff| = 0.00e+00.

| Days | resid | add | stock | STID on k days (Nibi) | best plain blend (Nibi) | neural selector (Nibi) | resid against T | best plain blend minus resid | 2 sigma for the line |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 3.2507 ± 0.0074 | 3.2492 ± 0.0045 | 3.8006 ± 0.0324 | 3.7863 ± 0.0304 | 3.2189 | nan | +4.01 % | -0.0318 | 0.0148 |
| 14 | 3.2315 ± 0.0412 | 3.2664 ± 0.0123 | 3.5684 ± 0.0143 | 3.5413 ± 0.0040 | 3.2263 | nan | +3.40 % | -0.0052 | 0.0825 |
| 30 | 3.1725 ± 0.0197 | 3.2158 ± 0.0174 | 3.3383 ± 0.0261 | 3.3414 ± 0.0315 | 3.1633 | 3.1387 | +1.51 % | -0.0092 | 0.0394 |
| 45 | 3.1260 ± 0.0016 | 3.1759 ± 0.0108 | 3.2554 ± 0.0226 | 3.2586 ± 0.0102 | 3.1424 | 3.1113 | +0.02 % | +0.0163 | 0.0098 |

R0b (30 days): stock on Trillium 3.338300642216167 against STID on k days of Nibi 3.3414026022995578; tolerance 0.0631; pass: True.
M-a (30 days): best plain blend minus resid = -0.009159048707848783; 2 sigma = 0.039416206512453915; pass: False.
M-b: smallest budget with resid at or below T: None days; pass (30 days or less): False.

## pemsbay

T = 1.5654, sigma_seed = 0.0011.  Chronos-2 of this root = 1.5698; stored joint forecast = 1.5698; max |diff| = 0.00e+00.

| Days | resid | add | stock | STID on k days (Nibi) | best plain blend (Nibi) | neural selector (Nibi) | resid against T | best plain blend minus resid | 2 sigma for the line |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 1.6558 ± 0.0168 | 1.6221 ± 0.0328 | 2.0356 ± 0.0316 | 2.0245 ± 0.0276 | 1.5822 | nan | +5.78 % | -0.0736 | 0.0335 |
| 14 | 1.5732 ± 0.0073 | 1.5860 ± 0.0074 | 1.8629 ± 0.0299 | 1.8709 ± 0.0275 | 1.5899 | nan | +0.50 % | +0.0167 | 0.0145 |
| 30 | 1.6104 ± 0.0109 | 1.5732 ± 0.0131 | 1.7629 ± 0.0015 | 1.7644 ± 0.0029 | 1.5769 | 1.5596 | +2.88 % | -0.0335 | 0.0218 |
| 45 | 1.5815 ± 0.0133 | 1.5700 ± 0.0049 | 1.7281 ± 0.0050 | 1.7294 ± 0.0054 | 1.5694 | 1.5602 | +1.03 % | -0.0121 | 0.0265 |

R0b (30 days): stock on Trillium 1.7629411770911894 against STID on k days of Nibi 1.7644021489347417; tolerance 0.0058; pass: True.
M-a (30 days): best plain blend minus resid = -0.03350563485350433; 2 sigma = 0.021808979473360662; pass: False.
M-b: smallest budget with resid at or below T: None days; pass (30 days or less): False.

## Lines

- R0b: pass (2 of 2 cities)
- Ma: fail (0 of 2 cities)
- Mb: fail (0 of 2 cities)
- R0a: pass (2 of 2 cities)
