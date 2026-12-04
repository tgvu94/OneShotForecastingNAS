# fmroute: the blend of STID and Chronos-2 against the days of data of STID, on the common test windows

Masked MAE in mph, mean of the 12 steps, every valid target.  STID of a budget reads the first b days of the record and
nothing else of the city; Chronos-2 is zero-shot.  A value is the mean ± the standard deviation (ddof = 1) over 3 seeds.

## metrla

Common test windows: 6748.  T: 3.1254.  sigma_seed: 0.0049.

| Row | MAE | Against T |
|---|---|---|
| stid, full training part (T) | 3.1254 ± 0.0049 | +0.00 % |
| chronos2 | 3.2189 ± 0.0000 | +2.99 % |
| mean of the two forecasts, full training part | 3.0870 ± 0.0022 | -1.23 % |

| Days of data | stid | mean of the two forecasts | one weight per city | weight of Chronos-2, per seed | fit windows | oracle per target (upper bound) | best plain blend against T | reaches T |
|---|---|---|---|---|---|---|---|---|
| 1 | 5.1441 ± 0.1385 | 3.9234 ± 0.0591 | absent | [] | 0 | 2.5981 ± 0.0152 | +25.53 % | False |
| 3 | 4.7931 ± 0.0953 | 3.8080 ± 0.0493 | 3.2482 ± 0.0147 | [0.95, 0.95, 0.9] | 54 | 2.6592 ± 0.0166 | +3.93 % | False |
| 7 | 3.7863 ± 0.0304 | 3.3548 ± 0.0126 | 3.2189 ± 0.0000 | [1.0, 1.0, 1.0] | 131 | 2.5883 ± 0.0180 | +2.99 % | False |
| 14 | 3.5413 ± 0.0040 | 3.2516 ± 0.0047 | 3.2263 ± 0.0044 | [0.6, 0.55, 0.6] | 266 | 2.5446 ± 0.0138 | +3.23 % | False |
| 30 | 3.3414 ± 0.0315 | 3.1633 ± 0.0086 | 3.1684 ± 0.0119 | [0.5, 0.45, 0.45] | 573 | 2.5187 ± 0.0156 | +1.22 % | False |
| 45 | 3.2586 ± 0.0102 | 3.1424 ± 0.0007 | 3.1484 ± 0.0030 | [0.4, 0.4, 0.45] | 861 | 2.5484 ± 0.0142 | +0.54 % | False |
| 60 | 3.2202 ± 0.0061 | 3.1244 ± 0.0026 | 3.1329 ± 0.0034 | [0.35, 0.35, 0.35] | 1149 | 2.5354 ± 0.0058 | -0.03 % | True |

b*: 60 days.

## pemsbay

Common test windows: 10317.  T: 1.5654.  sigma_seed: 0.0011.

| Row | MAE | Against T |
|---|---|---|
| stid, full training part (T) | 1.5654 ± 0.0011 | +0.00 % |
| chronos2 | 1.5698 ± 0.0000 | +0.29 % |
| mean of the two forecasts, full training part | 1.5092 ± 0.0008 | -3.59 % |

| Days of data | stid | mean of the two forecasts | one weight per city | weight of Chronos-2, per seed | fit windows | oracle per target (upper bound) | best plain blend against T | reaches T |
|---|---|---|---|---|---|---|---|---|
| 1 | 2.4615 ± 0.0643 | 1.9040 ± 0.0260 | absent | [] | 0 | 1.3114 ± 0.0018 | +21.64 % | False |
| 3 | 2.1261 ± 0.0070 | 1.7493 ± 0.0029 | 1.5791 ± 0.0028 | [0.95, 0.9, 0.9] | 54 | 1.2872 ± 0.0098 | +0.88 % | False |
| 7 | 2.0245 ± 0.0276 | 1.7074 ± 0.0104 | 1.5822 ± 0.0036 | [0.85, 0.9, 0.85] | 131 | 1.2728 ± 0.0022 | +1.08 % | False |
| 14 | 1.8709 ± 0.0275 | 1.6256 ± 0.0060 | 1.5899 ± 0.0096 | [0.6, 0.65, 0.65] | 266 | 1.2360 ± 0.0086 | +1.57 % | False |
| 30 | 1.7644 ± 0.0029 | 1.5866 ± 0.0010 | 1.5769 ± 0.0009 | [0.55, 0.55, 0.55] | 573 | 1.2231 ± 0.0015 | +0.74 % | False |
| 45 | 1.7294 ± 0.0054 | 1.5694 ± 0.0005 | 1.6153 ± 0.0018 | [0.3, 0.3, 0.3] | 861 | 1.2128 ± 0.0024 | +0.26 % | False |
| 60 | 1.6944 ± 0.0037 | 1.5596 ± 0.0018 | 1.5536 ± 0.0016 | [0.55, 0.55, 0.55] | 1149 | 1.2156 ± 0.0026 | -0.75 % | True |

b*: 60 days.

**Line: continue.**
