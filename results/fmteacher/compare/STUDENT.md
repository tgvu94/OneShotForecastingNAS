# fmteacher: STID with soft targets of zero-shot Chronos-2 against STID with the labels alone

Masked MAE in the raw unit (mph), mean of the 12 steps, on the common test windows; a target of 0 is missing.  A value
with ± is the mean and the standard deviation (ddof = 1) over the seeds.  The regime columns hold the targets of a window
with that regime label (absolute rule).  A positive gain means that the arm has the lower error.

## metrla

Common test windows: 6748; sensors: 207.

Standard deviation of 'labels' over its seeds: 0.0089.  Room: 0.0459.

| Arm | seeds | all | free | transition | congested | gain | in sd | share of room |
|---|---|---|---|---|---|---|---|---|
| chronos2, zero-shot | - | 3.2189 | 1.4498 | 5.8643 | 4.3574 | | | |
| 0.5 * labels + 0.5 * chronos2 | 3 | 3.0905 ± 0.0058 | 1.4018 ± 0.0024 | 5.5888 ± 0.0090 | 4.6657 ± 0.0768 | | | |
| labels | 0 1 2 | 3.1364 ± 0.0089 | 1.4055 ± 0.0031 | 5.6594 ± 0.0154 | 5.2961 ± 0.1549 | | | |
| chronos2_w025 | 0 1 2 | 3.1285 ± 0.0055 | 1.4073 ± 0.0030 | 5.6627 ± 0.0192 | 4.7980 ± 0.0753 | +0.0079 | +0.9 | +0.17 |
| chronos2_w050 | 0 1 2 | 3.1405 ± 0.0019 | 1.4159 ± 0.0020 | 5.6937 ± 0.0035 | 4.5695 ± 0.0761 | -0.0041 | -0.5 | -0.09 |
| chronos2_w100 | 0 1 2 | 3.1664 ± 0.0103 | 1.4223 ± 0.0059 | 5.7371 ± 0.0086 | 4.7776 ± 0.1119 | -0.0300 | -3.4 | -0.65 |

Per seed, every valid target:

| Arm | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| labels | 3.1348 | 3.1284 | 3.1461 |
| chronos2_w025 | 3.1326 | 3.1306 | 3.1222 |
| chronos2_w050 | 3.1390 | 3.1398 | 3.1427 |
| chronos2_w100 | 3.1609 | 3.1600 | 3.1783 |

## pemsbay

Common test windows: 10317; sensors: 325.

Standard deviation of 'labels' over its seeds: 0.0044.  Room: 0.0546.

| Arm | seeds | all | free | transition | congested | gain | in sd | share of room |
|---|---|---|---|---|---|---|---|---|
| chronos2, zero-shot | - | 1.5698 | 0.8751 | 5.4889 | 3.4464 | | | |
| 0.5 * labels + 0.5 * chronos2 | 3 | 1.5088 ± 0.0004 | 0.8641 ± 0.0001 | 5.1432 ± 0.0014 | 3.2956 ± 0.0502 | | | |
| labels | 0 1 2 | 1.5634 ± 0.0044 | 0.9126 ± 0.0010 | 5.2272 ± 0.0197 | 3.4459 ± 0.1028 | | | |
| chronos2_w025 | 0 1 2 | 1.5685 ± 0.0033 | 0.9095 ± 0.0029 | 5.2849 ± 0.0093 | 3.3658 ± 0.0797 | -0.0051 | -1.2 | -0.09 |
| chronos2_w050 | 0 1 2 | 1.5786 ± 0.0012 | 0.9114 ± 0.0021 | 5.3400 ± 0.0001 | 3.4168 ± 0.1263 | -0.0152 | -3.5 | -0.28 |
| chronos2_w100 | 0 1 2 | 1.5883 ± 0.0027 | 0.9143 ± 0.0021 | 5.3873 ± 0.0054 | 3.4631 ± 0.1315 | -0.0249 | -5.7 | -0.46 |

Per seed, every valid target:

| Arm | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| labels | 1.5682 | 1.5625 | 1.5596 |
| chronos2_w025 | 1.5723 | 1.5671 | 1.5662 |
| chronos2_w050 | 1.5797 | 1.5773 | 1.5789 |
| chronos2_w100 | 1.5895 | 1.5852 | 1.5902 |
