# ctxwriter: the gate of the bounded step of `wfc`

Validation portion, new sensors, one window of 8. Measure: the MAE over steps 1 to 12 as a ratio to `same` (the seed mean of the calibrated checkpoint of the target year). Gate: at h = 64, `fit` minus `wfc` is at least 0.015, at 3 of 4 periods.

| Period | `h64_fit` | `h64_wrec` | `h64_wfc` | `h16_fit` | `h16_wrec` | `h16_wfc` | stored `h64_fit` | `fit` - `wfc`, h64 (days) | `fit` - `wrec`, h64 | `wrec` - `wfc`, h64 | Gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pems06:2020 | 1.1263 | 1.1063 | 1.1063 | 1.1506 | 1.1192 | 1.1192 | 1.1263 | 0.0202 (0.0156) | 0.0202 (0.0156) | 0.0000 (0.0000) | pass |
| pems06:2025 | 1.0626 | 1.0495 | 1.0495 | 1.0882 | 1.0634 | 1.0634 | 1.0626 | 0.0132 (0.0090) | 0.0132 (0.0090) | 0.0000 (0.0000) | fail |
| pems03:2020 | 1.0853 | 1.0746 | 1.0744 | 1.1118 | 1.0896 | 1.0911 | 1.0853 | 0.0115 (0.0045) | 0.0113 (0.0039) | 0.0002 (-0.0006) | fail |
| pems03:2025 | 1.0923 | 1.0805 | 1.0805 | 1.1091 | 1.0924 | 1.0924 | 1.0923 | 0.0123 (0.0063) | 0.0123 (0.0063) | 0.0000 (0.0000) | fail |

**Gate: fail, 1 of 4.** A difference cell gives the mean over the days in units of `same` and, in parentheses, the lower end of the one-sided 95 % interval. The gate reads the difference of the ratios of the whole portion.
