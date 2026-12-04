# fmroute: the neural selector on a budget of days, on the common test windows

Masked MAE in mph, mean of the 12 steps, every valid target.  STID, its fold models and the selector read the first b days of
the record and nothing else of the city; the form, the epoch and the shift are chosen on the early-stop windows of the budget.
T is STID on the full training part.  P is the best plain blend of the budget (BUDGET_TEST.md).  A value is the mean ± the
standard deviation (ddof = 1) over 3 seeds; sigma_seed is that of T.

## metrla

T: 3.1254.  sigma_seed: 0.0049.

| Days of data | stid | mean of the two forecasts | one weight per city | neural selector | form, epoch, shift | fit windows | choice windows | selector against T | P minus selector, in sigma_seed | reaches T | below P by more than 2 sigma_seed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 3.3414 ± 0.0315 | 3.1633 ± 0.0086 | 3.1684 ± 0.0119 | 3.1387 ± 0.0057 | step_pool, 9, +0.50 | 2174 | 573 | +0.43 % | +5.0 | False | True |
| 45 | 3.2586 ± 0.0102 | 3.1424 ± 0.0007 | 3.1484 ± 0.0030 | 3.1113 ± 0.0040 | step_pool, 18, +0.00 | 3326 | 861 | -0.45 % | +6.3 | True | True |

Every form with its own epoch and shift (the form is chosen on the budget; this table is not a choice):

| Days of data | one | one_pool | step | step_pool |
|---|---|---|---|---|
| 30 | 3.1438 ± 0.0092 | 3.1449 ± 0.0118 | 3.1513 ± 0.0134 | 3.1387 ± 0.0057 |
| 45 | 3.1249 ± 0.0013 | 3.1214 ± 0.0113 | 3.1444 ± 0.0126 | 3.1113 ± 0.0040 |

## pemsbay

T: 1.5654.  sigma_seed: 0.0011.

| Days of data | stid | mean of the two forecasts | one weight per city | neural selector | form, epoch, shift | fit windows | choice windows | selector against T | P minus selector, in sigma_seed | reaches T | below P by more than 2 sigma_seed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | 1.7644 ± 0.0029 | 1.5866 ± 0.0010 | 1.5769 ± 0.0009 | 1.5596 ± 0.0092 | step_pool, 37, +0.75 | 2174 | 573 | -0.37 % | +15.4 | True | True |
| 45 | 1.7294 ± 0.0054 | 1.5694 ± 0.0005 | 1.6153 ± 0.0018 | 1.5602 ± 0.0016 | step_pool, 28, +0.25 | 3326 | 861 | -0.33 % | +8.3 | True | True |

Every form with its own epoch and shift (the form is chosen on the budget; this table is not a choice):

| Days of data | one | one_pool | step | step_pool |
|---|---|---|---|---|
| 30 | 1.5673 ± 0.0091 | 1.5690 ± 0.0046 | 1.5608 ± 0.0065 | 1.5596 ± 0.0092 |
| 45 | 1.5707 ± 0.0050 | 1.5612 ± 0.0023 | 1.5570 ± 0.0106 | 1.5602 ± 0.0016 |

**Line: weak pass.**
