# fmshort: a new city with less than one week of data

Masked MAE, mean of the 12 steps, on every 6th common test window (METR-LA: every 12th), mean ± the standard deviation (ddof = 1) over 3 seeds.
T*: STID on the full training part.  Every other column reads the last b days of the city and is not trained there.  Z2 and Z3: Chronos-2 and
chronos-3-small, no training.  F: Chronos-2 fine-tuned on other cities with contexts of 7 and 14 days (fmtune).  Own: the base model (chronos-3-small)
fine-tuned on other cities with short contexts and the clock.  Borrow: own with the missing days from matched sensors of other cities.
Random: the model of borrow with random donors.  Z borrow: the base model with the borrowed days, no training.

## pems04

T* = 17.9889 ± 0.0264.

| Days | Z2 | Z3 | F | own | borrow | random | Z borrow |
|---|---|---|---|---|---|---|---|
| 1 | 22.5243 (+25.21 %) | 21.7470 (+20.89 %) | 20.6983 ± 0.0755 (+15.06 %) | 19.5820 ± 0.0686 (+8.86 %) |  |  | 20.6359 (+14.71 %) |
| 2 | 20.5984 (+14.51 %) | 19.5405 (+8.63 %) | 19.6331 ± 0.0458 (+9.14 %) | 19.0895 ± 0.0981 (+6.12 %) |  |  | 19.5436 (+8.64 %) |
| 3 | 20.3433 (+13.09 %) | 19.2252 (+6.87 %) | 19.2477 ± 0.0111 (+7.00 %) | 18.7755 ± 0.0737 (+4.37 %) |  |  | 19.2337 (+6.92 %) |
| 5 | 19.4025 (+7.86 %) | 18.5563 (+3.15 %) | 18.5092 ± 0.0261 (+2.89 %) | 18.4745 ± 0.1023 (+2.70 %) |  |  | 18.5822 (+3.30 %) |
| 7 | 18.5333 (+3.03 %) | 17.8838 (-0.58 %) | 17.5924 ± 0.0437 (-2.20 %) | 17.7904 ± 0.0830 (-1.10 %) |  |  |  |
| 14 | 18.0065 (+0.10 %) | 17.0835 (-5.03 %) | 17.2158 ± 0.0271 (-4.30 %) |  |  |  |  |

First budget at or below T*: Z2 none, Z3 7, F 7, own 7, borrow none.
At 3 days, 10 and 60 minutes ahead: Z2 17.73 and 23.34, Z3 17.11 and 21.55, F 17.40 and 21.35, own 17.13 and 20.51, Z borrow 17.29 and 21.33.

## pems08

T* = 13.4947 ± 0.0027.

| Days | Z2 | Z3 | F | own | borrow | random | Z borrow |
|---|---|---|---|---|---|---|---|
| 1 | 18.2318 (+35.10 %) | 17.3073 (+28.25 %) | 17.1671 ± 0.0223 (+27.21 %) | 15.3255 ± 0.1346 (+13.57 %) |  |  | 16.0157 (+18.68 %) |
| 2 | 16.5008 (+22.28 %) | 15.2617 (+13.09 %) | 15.8117 ± 0.0273 (+17.17 %) | 14.9136 ± 0.0766 (+10.51 %) |  |  | 15.1866 (+12.54 %) |
| 3 | 16.2288 (+20.26 %) | 15.0078 (+11.21 %) | 15.3936 ± 0.0147 (+14.07 %) | 14.4775 ± 0.0286 (+7.28 %) |  |  | 14.8797 (+10.26 %) |
| 5 | 15.5568 (+15.28 %) | 14.5216 (+7.61 %) | 14.6993 ± 0.0232 (+8.93 %) | 14.2412 ± 0.0861 (+5.53 %) |  |  | 14.3955 (+6.68 %) |
| 7 | 14.6101 (+8.26 %) | 13.7799 (+2.11 %) | 13.5173 ± 0.0327 (+0.17 %) | 13.3845 ± 0.0121 (-0.82 %) |  |  |  |
| 14 | 13.4278 (-0.50 %) | 12.1262 (-10.14 %) | 12.5488 ± 0.0097 (-7.01 %) |  |  |  |  |

First budget at or below T*: Z2 14, Z3 14, F 14, own 7, borrow none.
At 3 days, 10 and 60 minutes ahead: Z2 13.85 and 19.22, Z3 13.10 and 17.39, F 13.50 and 17.79, own 13.09 and 16.08, Z borrow 13.25 and 16.69.

## metrla

T* = 3.1293 ± 0.0018.

| Days | Z2 | Z3 | F | own | borrow | random | Z borrow |
|---|---|---|---|---|---|---|---|
| 1 | 3.6845 (+17.74 %) | 3.6899 (+17.91 %) | 3.5768 ± 0.0141 (+14.30 %) | 3.3004 ± 0.0155 (+5.47 %) |  |  | 3.4307 (+9.63 %) |
| 2 | 3.4505 (+10.27 %) | 3.3454 (+6.91 %) | 3.3905 ± 0.0038 (+8.35 %) | 3.2407 ± 0.0103 (+3.56 %) |  |  | 3.2883 (+5.08 %) |
| 3 | 3.4414 (+9.97 %) | 3.3098 (+5.77 %) | 3.3662 ± 0.0051 (+7.57 %) | 3.1991 ± 0.0065 (+2.23 %) |  |  | 3.2591 (+4.15 %) |
| 5 | 3.3447 (+6.88 %) | 3.2041 (+2.39 %) | 3.2611 ± 0.0053 (+4.21 %) | 3.1561 ± 0.0040 (+0.86 %) |  |  | 3.1896 (+1.93 %) |
| 7 | 3.2311 (+3.25 %) | 3.0812 (-1.54 %) | 3.1251 ± 0.0040 (-0.13 %) | 3.0660 ± 0.0011 (-2.02 %) |  |  |  |
| 14 | 3.1753 (+1.47 %) | 3.0008 (-4.11 %) | 3.0882 ± 0.0052 (-1.31 %) |  |  |  |  |

First budget at or below T*: Z2 none, Z3 7, F 7, own 7, borrow none.
At 3 days, 10 and 60 minutes ahead: Z2 2.69 and 4.18, Z3 2.61 and 3.98, F 2.67 and 4.05, own 2.59 and 3.76, Z borrow 2.63 and 3.83.

## pemsbay

T* = 1.5281 ± 0.0027.

| Days | Z2 | Z3 | F | own | borrow | random | Z borrow |
|---|---|---|---|---|---|---|---|
| 1 | 1.9420 (+27.09 %) | 1.8051 (+18.13 %) | 1.7261 ± 0.0129 (+12.96 %) | 1.6374 ± 0.0030 (+7.15 %) |  |  | 1.7508 (+14.57 %) |
| 2 | 1.7392 (+13.82 %) | 1.6409 (+7.38 %) | 1.6554 ± 0.0010 (+8.34 %) | 1.5948 ± 0.0019 (+4.37 %) |  |  | 1.6423 (+7.47 %) |
| 3 | 1.7276 (+13.06 %) | 1.6121 (+5.50 %) | 1.6278 ± 0.0044 (+6.53 %) | 1.5674 ± 0.0005 (+2.57 %) |  |  | 1.5992 (+4.66 %) |
| 5 | 1.6439 (+7.58 %) | 1.5317 (+0.24 %) | 1.5565 ± 0.0034 (+1.86 %) | 1.5350 ± 0.0029 (+0.46 %) |  |  | 1.5427 (+0.96 %) |
| 7 | 1.5623 (+2.24 %) | 1.4642 (-4.18 %) | 1.4914 ± 0.0042 (-2.40 %) | 1.4695 ± 0.0049 (-3.83 %) |  |  |  |
| 14 | 1.5071 (-1.37 %) | 1.4138 (-7.48 %) | 1.4456 ± 0.0040 (-5.40 %) |  |  |  |  |

First budget at or below T*: Z2 14, Z3 7, F 7, own 7, borrow none.
At 3 days, 10 and 60 minutes ahead: Z2 1.17 and 2.23, Z3 1.10 and 2.05, F 1.17 and 2.02, own 1.12 and 1.92, Z borrow 1.11 and 1.98.

## Lines

- Line N (Z3 below F at 14 days by two standard deviations of F): 4 of 4 cities ['pems04', 'pems08', 'metrla', 'pemsbay']; needs 3.
- Line A (own below Z2, Z3 and F at 3 days by two standard deviations): 4 of 4 cities ['pems04', 'pems08', 'metrla', 'pemsbay']; needs 3.
- Line B (own or borrow reaches T* with 5 days or less, and with fewer days than Z2, Z3 and F): 0 of 4 cities []; needs 2.
- Line C (borrow below Z2, Z3, F and own by 1 percent and by two standard deviations): not run, its gate is not met.
