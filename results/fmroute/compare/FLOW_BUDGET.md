# fmroute at the flow cities: STID on a budget of days, Chronos-2, the neural selector and FlexST on the common test windows

Masked MAE of the flow, mean of the 12 steps, every valid target (a raw 0 is not valid).  The test part is the last 20 % of the
record.  A model of a budget reads the first b days of the record and nothing else of the city.  T is STID on the full
training part.  P is the best plain blend of the budget (the mean of the two forecasts, or one weight per city).  F is FlexST
(pre-trained on 10 other datasets, one run) with its released fit on the budget.  A value is the mean ± the standard
deviation (ddof = 1) over 3 seeds; sigma_seed is that of T.

## pems04

Common test windows: 3292.  Valid share of the targets: 0.9868.  Full training part: 35.4 days.

| Row with no budget | MAE | Against T |
|---|---|---|
| T, stid on the full training part | 18.3609 ± 0.0221 | +0.00 % |
| C, chronos2, zero-shot | 18.5449 | +1.00 % |
| flexst with no fit | 24.4489 | +33.16 % |

| Days of data | stid | mean of the two forecasts | one weight per city (weights; fit windows) | neural selector (form, epoch, shift; fit, choice windows) | flexst with a fit | oracle per target (upper bound) | best of our rows against T | P minus selector, in sigma_seed | flexst minus best of our rows, in sigma_seed |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 43.3373 ± 13.7829 | 27.8488 ± 5.3825 | absent ([]; 0) | absent | 25.8879 ± 0.0800 | 15.3307 ± 0.2120 | +51.67 % | absent | -88.8 |
| 3 | 27.4063 ± 0.5346 | 21.2975 ± 0.2318 | 18.9703 ± 0.2439 ([0.75, 0.85, 0.85]; 54) | absent | 23.7248 ± 0.0125 | 14.9554 ± 0.0392 | +3.32 % | absent | +215.3 |
| 7 | 23.4442 ± 0.3658 | 19.8517 ± 0.0872 | 18.5390 ± 0.0184 ([1.0, 0.9, 0.95]; 131) | absent | 23.5307 ± 0.0326 | 15.0752 ± 0.1322 | +0.97 % | absent | +226.0 |
| 14 | 19.8212 ± 0.0302 | 18.4041 ± 0.0067 | 18.5732 ± 0.0037 ([0.4, 0.4, 0.4]; 266) | 18.4520 ± 0.0693 (step_pool, 1, -1.00; 948, 266) | 22.9774 ± 0.0174 | 14.7402 ± 0.0344 | +0.24 % | -2.2 | +207.1 |
| 21 | 19.0645 ± 0.0547 | 18.1196 ± 0.0178 | 18.2632 ± 0.0261 ([0.35, 0.35, 0.35]; 400) | 18.0305 ± 0.0584 (one, 4, +0.00; 1483, 400) | absent | 14.6503 ± 0.0320 | -1.80 % | +4.0 | absent |
| 28 | 18.7466 ± 0.0379 | 17.9955 ± 0.0100 | 18.0845 ± 0.0166 ([0.35, 0.35, 0.35]; 534) | 17.8865 ± 0.0129 (step_pool, 38, +0.25; 2023, 534) | 22.7830 ± 0.0034 | 14.6167 ± 0.0122 | -2.58 % | +4.9 | +221.7 |

Lines at this city: {"plain_14": false, "flexst rows": 5, "pass_21": true, "pass_28": true, "flexst_every": false}

## pems08

Common test windows: 3465.  Valid share of the targets: 0.9965.  Full training part: 37.2 days.

| Row with no budget | MAE | Against T |
|---|---|---|
| T, stid on the full training part | 14.1446 ± 0.0280 | +0.00 % |
| C, chronos2, zero-shot | 14.5944 | +3.18 % |
| flexst with no fit | 19.8432 | +40.29 % |

| Days of data | stid | mean of the two forecasts | one weight per city (weights; fit windows) | neural selector (form, epoch, shift; fit, choice windows) | flexst with a fit | oracle per target (upper bound) | best of our rows against T | P minus selector, in sigma_seed | flexst minus best of our rows, in sigma_seed |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 30.7102 ± 0.4312 | 20.3179 ± 0.2255 | absent ([]; 0) | absent | 19.3345 ± 0.0099 | 11.8658 ± 0.0967 | +43.64 % | absent | -35.1 |
| 3 | 23.0038 ± 2.1655 | 17.3305 ± 0.7990 | 15.3129 ± 0.3445 ([0.8, 0.75, 0.75]; 54) | absent | 18.4319 ± 0.0106 | 11.7342 ± 0.0391 | +8.26 % | absent | +111.5 |
| 7 | 18.9296 ± 0.4483 | 15.6635 ± 0.1618 | 14.5777 ± 0.0290 ([0.95, 1.0, 1.0]; 131) | absent | 17.9498 ± 0.0182 | 11.3876 ± 0.0896 | +3.06 % | absent | +120.5 |
| 14 | 16.2407 ± 0.0199 | 14.6159 ± 0.0116 | 14.3505 ± 0.0080 ([0.75, 0.75, 0.75]; 266) | 14.0865 ± 0.0551 (one, 3, +0.25; 948, 266) | 17.3818 ± 0.0091 | 11.1110 ± 0.0312 | -0.41 % | +9.4 | +117.8 |
| 21 | 15.7603 ± 0.0223 | 14.4346 ± 0.0048 | 14.4346 ± 0.0048 ([0.5, 0.5, 0.5]; 400) | 13.9048 ± 0.0616 (one_pool, 5, +0.00; 1483, 400) | absent | 11.0398 ± 0.0279 | -1.70 % | +18.9 | absent |
| 28 | 15.0933 ± 0.0499 | 14.1633 ± 0.0174 | 14.3819 ± 0.0290 ([0.3, 0.3, 0.3]; 534) | 13.8459 ± 0.0407 (step_pool, 22, +0.25; 2023, 534) | 17.0890 ± 0.0119 | 10.9534 ± 0.0152 | -2.11 % | +11.3 | +115.9 |

Lines at this city: {"plain_14": false, "flexst rows": 5, "pass_21": true, "pass_28": true, "flexst_every": false}

**Lines: {"reference, no case in error": false, "no room for a method": false, "selector": "pass"}**
