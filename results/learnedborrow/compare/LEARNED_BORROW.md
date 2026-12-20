# learnedborrow: donor weights for a new sensor, learned on other cities

Chronos-2 with one week of context, test portion, one window of 8, 12 steps, the new sensors (20 % of each city, simulated arrival).
`learned` is the mean error of 5 seeds (the standard deviation, ddof = 1, over the seeds).

## The MAE as a ratio to `week`, the real record of the new sensor

| Arm | pems04 | pems08 | metrla | pemsbay |
|---|---|---|---|---|
| 64 windows, `fit` | 1.1410 | 1.1403 | 1.2343 | 1.1396 |
| 64 windows, `fit_tuned` | 1.1425 | 1.1450 | 1.2343 | 1.1396 |
| 64 windows, `learned` | 1.1283 (0.0012) | 1.1365 (0.0002) | 1.2239 (0.0010) | 1.1054 (0.0007) |
| 64 windows, `weights_s0` | 1.1299 | 1.1379 | 1.2237 | 1.1059 |
| 64 windows, `scales_s0` | 1.1399 | 1.1391 | 1.2352 | 1.1361 |
| 64 windows, `cgridge` | 1.1864 | 1.1870 | 1.2033 | 1.1664 |
| 64 windows, `raefcode` | 1.3394 | 1.3438 | 1.2696 | 1.3502 |
| 64 windows, `short` | 1.4658 | 1.5194 | 1.3153 | 1.3949 |
| 16 windows, `fit` | 1.1790 | 1.1467 | 1.2774 | 1.1665 |
| 16 windows, `fit_tuned` | 1.1738 | 1.1500 | 1.2735 | 1.1640 |
| 16 windows, `learned` | 1.1602 (0.0015) | 1.1378 (0.0016) | 1.2598 (0.0012) | 1.1271 (0.0014) |
| MAE of `week` | 19.3012 | 14.8487 | 3.2075 | 1.6395 |

## The error of the borrowed rows over the mean of the real record

| Arm | pems04 | pems08 | metrla | pemsbay |
|---|---|---|---|---|
| 64 windows, `fit` | 0.1762 | 0.1315 | 0.0855 | 0.0572 |
| 64 windows, `fit_tuned` | 0.1766 | 0.1353 | 0.0855 | 0.0572 |
| 64 windows, `learned` | 0.1699 | 0.1250 | 0.0765 | 0.0461 |
| 64 windows, `weights_s0` | 0.1705 | 0.1254 | 0.0782 | 0.0463 |
| 64 windows, `scales_s0` | 0.1752 | 0.1314 | 0.0836 | 0.0568 |
| 64 windows, `cgridge` | 0.2127 | 0.1627 | 0.0897 | 0.0616 |
| 64 windows, `raefcode` | 0.6382 | 0.5133 | 0.1575 | 0.1189 |
| 16 windows, `fit` | 0.2265 | 0.1579 | 0.1003 | 0.0653 |
| 16 windows, `fit_tuned` | 0.2210 | 0.1608 | 0.0981 | 0.0640 |
| 16 windows, `learned` | 0.2089 | 0.1444 | 0.0879 | 0.0522 |

## Lines

Each cell: the change of the MAE; the mean difference over the days in units of `week` (lower end of the one-sided 95 % interval). A line needs 3 of 4 cities.

| Line | pems04 | pems08 | metrla | pemsbay | Result |
|---|---|---|---|---|---|
| M: `learned` below `fit` by more than 1 %, 64 windows | -1.11 %; 0.0128 (0.0101) pass | -0.33 %; 0.0038 (0.0002) | -0.85 %; 0.0097 (0.0053) | -3.00 %; 0.0292 (0.0206) pass | fail, 2 of 4 |
| C: `learned` below `fit_tuned`, 64 windows | -1.25 %; 0.0144 (0.0107) pass | -0.74 %; 0.0087 (0.0028) pass | -0.85 %; 0.0097 (0.0053) pass | -3.00 %; 0.0292 (0.0206) pass | **pass**, 4 of 4 |
| M16: `learned` below `fit` by more than 1 %, 16 windows | -1.59 %; 0.0189 (0.0140) pass | -0.78 %; 0.0091 (0.0053) | -1.37 %; 0.0163 (0.0089) pass | -3.38 %; 0.0337 (0.0239) pass | **pass**, 3 of 4 |
| D: `learned` at 16 windows at or below `fit` at 64 windows | +1.69 %; -0.0197 (-0.0309) | -0.22 %; 0.0021 (-0.0035) pass | +2.06 %; -0.0356 (-0.0814) | -1.10 %; 0.0089 (0.0023) pass | fail, 2 of 4 |

## Counts

| City | Windows | New sensors | Days | Windows with no donor | Targets lost to a forecast that is not finite | Seconds |
|---|---|---|---|---|---|---|
| pems04 | 422 | 61 | 12 | 0 | 0 | 2943 |
| pems08 | 444 | 34 | 12 | 0 | 0 | 1796 |
| metrla | 854 | 41 | 24 | 403 | 0 | 3928 |
| pemsbay | 1300 | 65 | 36 | 0 | 0 | 9116 |
