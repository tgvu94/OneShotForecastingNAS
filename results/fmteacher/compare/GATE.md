# fmteacher: the stored forecasts of STID and of zero-shot Chronos-2 on the common test windows

Masked MAE in the raw unit (mph), mean of the 12 steps; a target of 0 is missing.  A value with ± is the mean and the
standard deviation (ddof = 1) over the 3 seeds of STID, or over the 3 pairs of seeds.  The regime columns hold the targets
of a window with that regime label (absolute rule).  The oracle rows and the best weight read the test split.

## metrla

Common test windows: 6748; sensors: 207.  Share of the valid targets: free 0.575, transition 0.361, congested 0.017.
Share of the sensors where chronos2 has the lower MAE: 0.163 ± 0.010.  Best weight of chronos2 per seed of stid: [0.3, 0.3, 0.4].

| Row | all | free | transition | congested |
|---|---|---|---|---|
| chronos2 | 3.2189 | 1.4498 | 5.8643 | 4.3574 |
| stid | 3.1254 ± 0.0049 | 1.4044 ± 0.0049 | 5.6457 ± 0.0166 | 5.0135 ± 0.1048 |
| share of targets where chronos2 has the lower error | 0.4874 ± 0.0004 | 0.4850 ± 0.0003 | 0.4892 ± 0.0015 | 0.5093 ± 0.0097 |
| mean of stid and chronos2 | 3.0870 ± 0.0022 | 1.4017 ± 0.0026 | 5.5861 ± 0.0082 | 4.5303 ± 0.0485 |
| oracle per regime | 3.1140 ± 0.0033 | 1.4044 ± 0.0049 | 5.6457 ± 0.0166 | 4.3574 ± 0.0000 |
| oracle per sensor and regime | 3.0927 ± 0.0029 | 1.3906 ± 0.0035 | 5.6203 ± 0.0129 | 4.1213 ± 0.0130 |
| oracle per target | 2.5316 ± 0.0026 | 1.1811 ± 0.0017 | 4.5673 ± 0.0100 | 3.2228 ± 0.0095 |
| best weight | 3.0800 ± 0.0033 | 1.3966 ± 0.0039 | 5.5668 ± 0.0122 | 4.6566 ± 0.0401 |
| mean of two stid seeds | 3.1125 ± 0.0025 | 1.4000 ± 0.0025 | 5.6228 ± 0.0084 | 4.9796 ± 0.0506 |
| mean of three stid seeds | 3.1082 | 1.3985 | 5.6151 | 4.9680 |
| mean of three stid seeds, then the mean with chronos2 | 3.0823 | 1.4002 | 5.5779 | 4.5160 |

## pemsbay

Common test windows: 10317; sensors: 325.  Share of the valid targets: free 0.845, transition 0.146, congested 0.008.
Share of the sensors where chronos2 has the lower MAE: 0.443 ± 0.000.  Best weight of chronos2 per seed of stid: [0.5, 0.5, 0.5].

| Row | all | free | transition | congested |
|---|---|---|---|---|
| chronos2 | 1.5698 | 0.8751 | 5.4889 | 3.4464 |
| stid | 1.5654 ± 0.0011 | 0.9154 ± 0.0009 | 5.2260 ± 0.0083 | 3.4170 ± 0.1500 |
| share of targets where chronos2 has the lower error | 0.5152 ± 0.0006 | 0.5202 ± 0.0005 | 0.4910 ± 0.0020 | 0.4398 ± 0.0065 |
| mean of stid and chronos2 | 1.5092 ± 0.0008 | 0.8652 ± 0.0005 | 5.1397 ± 0.0027 | 3.2802 ± 0.0878 |
| oracle per regime | 1.5309 ± 0.0005 | 0.8751 ± 0.0000 | 5.2260 ± 0.0083 | 3.3790 ± 0.1167 |
| oracle per sensor and regime | 1.5038 ± 0.0005 | 0.8677 ± 0.0004 | 5.1103 ± 0.0055 | 2.9068 ± 0.0977 |
| oracle per target | 1.2040 ± 0.0011 | 0.7001 ± 0.0013 | 4.0627 ± 0.0066 | 2.2835 ± 0.0731 |
| best weight | 1.5092 ± 0.0008 | 0.8652 ± 0.0005 | 5.1397 ± 0.0027 | 3.2802 ± 0.0878 |
| mean of two stid seeds | 1.5578 ± 0.0005 | 0.9112 ± 0.0006 | 5.2000 ± 0.0038 | 3.3977 ± 0.0758 |
| mean of three stid seeds | 1.5553 | 0.9097 | 5.1913 | 3.3912 |
| mean of three stid seeds, then the mean with chronos2 | 1.5065 | 0.8636 | 5.1313 | 3.2736 |
