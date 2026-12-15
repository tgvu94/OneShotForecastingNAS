# fmroute: the neural selector with STID of the input length that the early-stop windows choose

Masked MAE, mean of the 12 steps, on the common test windows, mean ± the standard deviation (ddof = 1) over 3 seeds; selector seed k
reads fold seed k and STID seed k.  T*, sigma*, L(b) and P*(b) come from LONG_INPUT.json.  The form, the epoch and the shift are
chosen on the early-stop windows of the budget.

| City | Days | L(b) | T* | P*(b) | Selector | Against T* | P*(b) minus selector, in sigma* | Below P*(b) by more than 2 sigma* | Reach | Stored selector, STID of 12 steps | Form, epoch, shift | Fit, choice windows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pems04 | 21 | 12 | 17.9864 | 18.1196 | 18.0104 ± 0.0297 | +0.13 % | +3.9 | True | False | 18.0305 ± 0.0584 | step, 21, +0.00 | 1499, 400 |
| pems04 | 28 | 288 | 17.9864 | 17.8446 | 17.7230 ± 0.0209 | -1.46 % | +4.3 | True | True | 17.8865 ± 0.0129 | step, 17, -0.25 | 2039, 534 |
| pems08 | 21 | 288 | 13.4983 | 13.9001 | 13.6553 ± 0.0094 | +1.16 % | +52.3 | True | False | 13.9048 ± 0.0616 | step_pool, 4, -1.00 | 1499, 400 |
| pems08 | 28 | 288 | 13.4983 | 13.7482 | 13.4669 ± 0.0094 | -0.23 % | +60.2 | True | True | 13.8459 ± 0.0407 | step_pool, 21, +0.00 | 2039, 534 |
| metrla | 30 | 12 | 3.1278 | 3.1618 | 3.1353 ± 0.0058 | +0.24 % | +8.7 | True | False | 3.1387 ± 0.0057 | step_pool, 11, +0.50 | 2190, 573 |
| metrla | 45 | 12 | 3.1278 | 3.1431 | 3.1186 ± 0.0124 | -0.30 % | +8.1 | True | True | 3.1113 ± 0.0040 | step_pool, 24, +0.25 | 3342, 861 |
| pemsbay | 30 | 12 | 1.5321 | 1.5761 | 1.5625 ± 0.0064 | +1.98 % | +5.0 | True | False | 1.5596 ± 0.0092 | step_pool, 40, +0.75 | 2190, 573 |
| pemsbay | 45 | 12 | 1.5321 | 1.5690 | 1.5699 ± 0.0087 | +2.47 % | -0.3 | False | False | 1.5602 ± 0.0016 | step_pool, 24, +0.25 | 3342, 861 |

Smallest budget with a reach, per city: {'pems04': 28, 'pems08': 28, 'metrla': 45}.

**Line of stage 2: pass (3 of 4 cities).**
