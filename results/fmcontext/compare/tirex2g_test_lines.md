# The borrowed context at new sensors with tirex2g: test portion

Measure: the MAE over steps 1 to 12 at the new sensors as a ratio to the calibrated checkpoint of the target year (`same`), on one window of 8. An arm of EvoST is the ratio of the means over five seeds. An arm of tirex2g or of Chronos-2 has no seed. M2 = `fit` with tirex2g; `chronos2 <cell>` is the cell with Chronos-2.

| Arm | pems06:2020 | pems06:2025 | pems03:2020 | pems03:2025 | Mean |
|---|---|---|---|---|---|
| `chronos2 h16_fit` | 1.142 | 1.097 | 1.107 | 1.101 | 1.112 |
| `chronos2 h64_fit` | 1.118 | 1.075 | 1.080 | 1.083 | 1.089 |
| `h16_cgridge` | 1.176 | 1.141 | 1.190 | 1.182 | 1.172 |
| `h16_fit` | 1.119 | 1.084 | 1.083 | 1.084 | 1.092 |
| `h64_cgridge` | 1.131 | 1.090 | 1.101 | 1.111 | 1.108 |
| `h64_fit` | 1.090 | 1.059 | 1.053 | 1.060 | 1.066 |
| `h64_raefcode` | 1.586 | 1.480 | 1.598 | 1.540 | 1.551 |
| `h64_rand` | 1.317 | 1.298 | 1.331 | 1.289 | 1.308 |
| `h64_short` | 1.455 | 1.381 | 1.452 | 1.414 | 1.425 |
| `week` | 0.966 | 0.976 | 0.908 | 0.934 | 0.946 |
| `c256_pinit` | - | 1.106 | - | 1.145 | - |
| `c256_prof0` | 1.150 | - | 1.128 | - | - |
| `same` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| R(256), the best rule at 256 windows | `c256_prof0` | `c256_pinit` | `c256_prof0` | `c256_pinit` | |
| MAE of `same` | 9.595 | 9.781 | 7.287 | 7.916 | |

## Lines

Each cell: the mean difference (lower end of the one-sided 95 % interval). A line passes at 3 of 4 periods with both 2025 periods among them.

| Line | pems06:2020 | pems06:2025 | pems03:2020 | pems03:2025 | Result |
|---|---|---|---|---|---|
| A2: R(256) - M2(64), pairs are the seeds | 0.060 (0.050) | 0.047 (0.041) | 0.075 (0.065) | 0.085 (0.076) | pass, 4 of 4 |
| B2: `raefcode` - M2(64), pairs are the days | 0.497 (0.449) | 0.422 (0.384) | 0.547 (0.509) | 0.480 (0.445) | pass, 4 of 4 |
| G2: `cgridge` - M2(64), pairs are the days | 0.040 (0.031) | 0.031 (0.023) | 0.049 (0.033) | 0.050 (0.044) | pass, 4 of 4 |
| G2-16: `cgridge` - M2(16), pairs are the days | 0.057 (0.052) | 0.056 (0.052) | 0.108 (0.082) | 0.098 (0.089) | pass, 4 of 4 |

## Reported, no line

Their error minus the error of M2. Positive: M2 is better.

| Against | pems06:2020 | pems06:2025 | pems03:2020 | pems03:2025 |
|---|---|---|---|---|
| R(256), pairs are the days: mean (lower end), days won | 0.061 (0.053), 6 of 6 | 0.048 (0.035), 6 of 6 | 0.075 (0.067), 6 of 6 | 0.085 (0.073), 6 of 6 |
| `short` - M2(64) | 0.364 (0.268) | 0.324 (0.252) | 0.397 (0.315) | 0.352 (0.289) |
| `rand` - M2(64) | 0.226 (0.156) | 0.240 (0.159) | 0.274 (0.189) | 0.226 (0.161) |
| `week` - M2(64) | -0.123 (-0.165) | -0.083 (-0.114) | -0.142 (-0.187) | -0.125 (-0.164) |
| Chronos-2 M(64) - M2(64) | 0.027 (0.007) | 0.016 (-0.000) | 0.028 (-0.003) | 0.024 (0.002) |
| Chronos-2 M(16) - M2(16) | 0.022 (0.002) | 0.012 (-0.005) | 0.025 (-0.003) | 0.018 (-0.002) |
