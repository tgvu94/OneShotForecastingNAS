# crossdistill: one small model for many cities, with no training at the new city

Masked MAE, mean of the 12 steps, on every 6th common test window (METR-LA: every 12th), mean ± the standard deviation (ddof = 1) over the seeds.
T*: STID on the full training part (results/fmtune/compare/CROSS_CITY.md).  Every other column reads the last 14 days and is not trained at the city.

| City | T* | Student, labels | Student, distilled | chronos-3-tiny | chronos-3-small | chronos-2 |
|---|---|---|---|---|---|---|
| pems04 | 17.9889 ± 0.0264 | 17.9465 ± 0.0127 (-0.24 %) | 19.9527 ± 0.6744 (+10.92 %) | 18.0532 (+0.36 %) | 17.0835 (-5.03 %) | 18.0064 (+0.10 %) |
| pems08 | 13.4947 ± 0.0027 | 13.1024 ± 0.0080 (-2.91 %) | 13.4251 ± 0.0126 (-0.52 %) | 13.4785 (-0.12 %) | 12.1261 (-10.14 %) | 13.4277 (-0.50 %) |
| metrla | 3.1293 ± 0.0018 | 3.3367 ± 0.0106 (+6.63 %) | 3.3238 ± 0.0054 (+6.22 %) | 3.1158 (-0.43 %) | 3.0008 (-4.11 %) | 3.1753 (+1.47 %) |
| pemsbay | 1.5281 ± 0.0027 | 1.6284 ± 0.0049 (+6.56 %) | 1.5732 ± 0.0011 (+2.95 %) | 1.4862 (-2.74 %) | 1.4139 (-7.48 %) | 1.5071 (-1.37 %) |

## Inference at the city (NVIDIA A100-SXM4-40GB MIG 3g.20gb)

Milliseconds of one forecast of the whole network, one forecast time at a time, and GPU-hours of one year with a forecast at every step of 5 minutes.

| City | Student | STID | chronos-3-tiny | chronos-3-small | chronos-2 |
|---|---|---|---|---|---|
| pems04 | 0.93 / 0.03 h | 0.53 / 0.02 h | 276.24 / 8.07 h | 1601.34 / 46.76 h | 568.52 / 16.60 h |
| pems08 | 0.86 / 0.03 h | 0.53 / 0.02 h | 152.37 / 4.45 h | 873.36 / 25.50 h | 308.51 / 9.01 h |
| metrla | 0.86 / 0.03 h | 0.52 / 0.02 h | 185.67 / 5.42 h | 1072.39 / 31.31 h | 381.42 / 11.14 h |
| pemsbay | 1.05 / 0.03 h | 0.53 / 0.02 h | 296.66 / 8.66 h | 1719.38 / 50.21 h | 614.42 / 17.94 h |

## Lines

- Line H: the label family is more than 3 percent above T* at 2 of 4 cities ['metrla', 'pemsbay']; stops at 3.
- Line M (distilled below labels by 1 percent and by two pooled standard deviations): 1 of 4 cities ['pemsbay']; needs 3.
- Line B (distilled at or below T* plus one standard deviation): 1 of 4 cities ['pems08']; needs 3.
- Line P (distilled below chronos-3-tiny at the same seconds or less): 1 of 4 cities ['pems08']; needs 3.
