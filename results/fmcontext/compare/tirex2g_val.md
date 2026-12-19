# The borrowed context at new sensors with tirex2g: validation portion

Measure: the MAE over steps 1 to 12 at the new sensors as a ratio to the calibrated checkpoint of the target year (`same`), on one window of 8. An arm of EvoST is the ratio of the means over five seeds. An arm of tirex2g or of Chronos-2 has no seed. M2 = `fit` with tirex2g; `chronos2 <cell>` is the cell with Chronos-2.

| Arm | pems06:2020 | pems06:2025 | pems03:2020 | pems03:2025 | Mean |
|---|---|---|---|---|---|
| `chronos2 h16_fit` | 1.151 | 1.088 | 1.112 | 1.109 | 1.115 |
| `chronos2 h64_fit` | 1.126 | 1.063 | 1.085 | 1.092 | 1.092 |
| `h16_cgridge` | 1.180 | 1.129 | 1.158 | 1.182 | 1.162 |
| `h16_fit` | 1.118 | 1.073 | 1.078 | 1.086 | 1.089 |
| `h64_cgridge` | 1.131 | 1.074 | 1.082 | 1.109 | 1.099 |
| `h64_fit` | 1.092 | 1.046 | 1.048 | 1.061 | 1.062 |
| `h64_raefcode` | 1.551 | 1.446 | 1.551 | 1.535 | 1.521 |
| `h64_rand` | 1.288 | 1.249 | 1.277 | 1.265 | 1.270 |
| `h64_short` | 1.418 | 1.339 | 1.404 | 1.386 | 1.387 |
| `week` | 0.985 | 0.971 | 0.929 | 0.947 | 0.958 |
| `c256_pinit` | - | 1.107 | - | 1.163 | - |
| `c256_prof0` | 1.181 | - | 1.159 | - | - |
| `same` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| R(256), the best rule at 256 windows | `c256_prof0` | `c256_pinit` | `c256_prof0` | `c256_pinit` | |
| MAE of `same` | 10.017 | 10.103 | 7.548 | 7.944 | |

## Lines

Each cell: the mean difference (lower end of the one-sided 95 % interval). A line passes at 3 of 4 periods with both 2025 periods among them.

| Line | pems06:2020 | pems06:2025 | pems03:2020 | pems03:2025 | Result |
|---|---|---|---|---|---|
| A2: R(256) - M2(64), pairs are the seeds | 0.089 (0.080) | 0.062 (0.056) | 0.110 (0.100) | 0.102 (0.093) | pass, 4 of 4 |
| B2: `raefcode` - M2(64), pairs are the days | 0.462 (0.411) | 0.401 (0.368) | 0.508 (0.429) | 0.476 (0.433) | pass, 4 of 4 |
| G2: `cgridge` - M2(64), pairs are the days | 0.039 (0.034) | 0.029 (0.024) | 0.035 (0.021) | 0.048 (0.038) | pass, 4 of 4 |
| G2-16: `cgridge` - M2(16), pairs are the days | 0.062 (0.050) | 0.057 (0.051) | 0.080 (0.063) | 0.096 (0.086) | pass, 4 of 4 |

## Reported, no line

Their error minus the error of M2. Positive: M2 is better.

| Against | pems06:2020 | pems06:2025 | pems03:2020 | pems03:2025 |
|---|---|---|---|---|
| R(256), pairs are the days: mean (lower end), days won | 0.088 (0.054), 6 of 6 | 0.062 (0.044), 6 of 6 | 0.109 (0.086), 6 of 6 | 0.103 (0.073), 6 of 6 |
| `short` - M2(64) | 0.330 (0.231) | 0.295 (0.214) | 0.362 (0.259) | 0.327 (0.249) |
| `rand` - M2(64) | 0.199 (0.140) | 0.205 (0.147) | 0.235 (0.154) | 0.208 (0.141) |
| `week` - M2(64) | -0.109 (-0.141) | -0.075 (-0.094) | -0.123 (-0.169) | -0.115 (-0.147) |
| Chronos-2 M(64) - M2(64) | 0.033 (0.015) | 0.016 (-0.006) | 0.035 (0.016) | 0.030 (0.013) |
| Chronos-2 M(16) - M2(16) | 0.031 (0.013) | 0.015 (-0.008) | 0.032 (0.015) | 0.022 (0.003) |
