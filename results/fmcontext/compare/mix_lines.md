# The borrowed context against a mix of the donor forecasts

Measure: the MAE over steps 1 to 12 at the new sensors as a ratio to `same`, on one window of 8. `mix` combines the forecasts of Chronos-2 at the donors (cell `weekold`) with the donors, the scales and the weights of `fit` at the same history. A difference is the error of the first arm minus the error of the second, in units of `same`: mean (lower end of the one-sided 95 % interval).

## Test portion

| Row | pems06:2020 | pems06:2025 | pems03:2020 | pems03:2025 |
|---|---|---|---|---|
| ratio `h16_fit` | 1.142 | 1.097 | 1.107 | 1.101 |
| ratio `h16_mix` | 1.150 | 1.109 | 1.127 | 1.124 |
| ratio `h256_fit` | 1.049 | 1.024 | 1.008 | 1.013 |
| ratio `h256_mix` | 1.102 | 1.070 | 1.070 | 1.091 |
| ratio `h64_fit` | 1.118 | 1.075 | 1.080 | 1.083 |
| ratio `h64_mix` | 1.149 | 1.102 | 1.125 | 1.130 |
| R(256) | `c256_prof0` 1.150 | `c256_pinit` 1.106 | `c256_prof0` 1.128 | `c256_pinit` 1.145 |
| mix - fit 16, pairs are the days | 0.008 (-0.000) | 0.012 (0.001) | 0.018 (0.005) | 0.023 (0.014) |
| fit - mix 16, pairs are the days | -0.008 (-0.015) | -0.012 (-0.022) | -0.018 (-0.032) | -0.023 (-0.032) |
| mix - fit 64, pairs are the days | 0.031 (0.020) | 0.027 (0.015) | 0.043 (0.020) | 0.047 (0.034) |
| fit - mix 64, pairs are the days | -0.031 (-0.042) | -0.027 (-0.038) | -0.043 (-0.066) | -0.047 (-0.060) |
| mix - fit 256, pairs are the days | 0.053 (0.043) | 0.046 (0.033) | 0.059 (0.037) | 0.077 (0.055) |
| fit - mix 256, pairs are the days | -0.053 (-0.063) | -0.046 (-0.058) | -0.059 (-0.082) | -0.077 (-0.100) |
| R(256) - mix 64, pairs are the seeds | 0.001 (-0.009) | 0.004 (-0.003) | 0.002 (-0.008) | 0.014 (0.007) |
| R(256) - fit 64, pairs are the seeds | 0.032 (0.022) | 0.031 (0.024) | 0.047 (0.037) | 0.062 (0.054) |
| sensor-windows at 16: no valid candidate, fewer than 3 own rows, all | 0, 1780, 64090 | 0, 300, 40222 | 0, 2165, 21658 | 0, 13300, 185198 |
| sensor-windows at 64: no valid candidate, fewer than 3 own rows, all | 0, 1768, 64090 | 0, 300, 40222 | 0, 2142, 21658 | 0, 10894, 185198 |
| sensor-windows at 256: no valid candidate, fewer than 3 own rows, all | 0, 1768, 64090 | 0, 300, 40222 | 0, 2142, 21658 | 0, 9475, 185198 |

## Line X

M(64) is better than `mix` at 64 windows at 4 of 4 periods; `mix` is better than M(64) at 0. **X passes: the context adds to the mix.**
