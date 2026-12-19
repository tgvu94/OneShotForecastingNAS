# The borrowed context on datasets outside the corpora of the two models: test portion

Measure: the MAE over steps 1 to 12 at the new sensors (20 % of the sensors, drawn with seed 0) as a ratio to `week` with Chronos-2, the real record of the new sensor, on one window of 8. M = `fit` with the model of the row.

| Arm | metrla | chengdu | shenzhen |
|---|---|---|---|
| `chronos2 h16_cgridge` | 1.238 | 1.281 | 1.295 |
| `chronos2 h16_fit` | 1.195 | 1.195 | 1.249 |
| `chronos2 h64_cgridge` | 1.203 | 1.198 | 1.221 |
| `chronos2 h64_fit` | 1.151 | 1.147 | 1.198 |
| `chronos2 h64_raefcode` | 1.270 | 1.407 | 1.405 |
| `chronos2 h64_rand` | - | 1.315 | 1.348 |
| `chronos2 h64_short` | 1.315 | 1.690 | 1.624 |
| `chronos2 week` | 1.000 | 1.000 | 1.000 |
| `tirex2g h16_cgridge` | 1.278 | 1.279 | 1.290 |
| `tirex2g h16_fit` | 1.210 | 1.201 | 1.259 |
| `tirex2g h64_cgridge` | 1.216 | 1.197 | 1.221 |
| `tirex2g h64_fit` | 1.148 | 1.153 | 1.207 |
| `tirex2g h64_raefcode` | 1.269 | 1.433 | 1.434 |
| `tirex2g h64_rand` | - | 1.352 | 1.368 |
| `tirex2g h64_short` | 1.261 | 1.604 | 1.537 |
| `tirex2g week` | 0.938 | 1.003 | 1.014 |
| New sensors | 41 | 105 | 125 |
| Windows | 854 | 429 | 429 |
| Days (pairs) | 23 | 23 | 23 |
| MAE of `chronos2 week` | 3.208 | 2.193 | 1.937 |

## Lines

Each cell: the mean difference (lower end of the one-sided 95 % interval), the days as pairs. A line passes for a model at 2 of 3 datasets.

| Line | Model | metrla | chengdu | shenzhen | Result |
|---|---|---|---|---|---|
| B3: `raefcode` - M(64) | Chronos-2 | 0.156 (0.054) | 0.265 (0.247) | 0.213 (0.192) | pass, 3 of 3 |
| B3: `raefcode` - M(64) | TiRex-2-g | 0.160 (0.058) | 0.285 (0.269) | 0.233 (0.213) | pass, 3 of 3 |
| G3: `cgridge` - M(64) | Chronos-2 | 0.045 (0.022) | 0.051 (0.047) | 0.024 (0.020) | pass, 3 of 3 |
| G3: `cgridge` - M(64) | TiRex-2-g | 0.065 (0.046) | 0.046 (0.041) | 0.015 (0.011) | pass, 3 of 3 |
| G3-16: `cgridge` - M(16) | Chronos-2 | 0.036 (0.016) | 0.087 (0.081) | 0.047 (0.042) | pass, 3 of 3 |
| G3-16: `cgridge` - M(16) | TiRex-2-g | 0.063 (0.042) | 0.079 (0.072) | 0.031 (0.027) | pass, 3 of 3 |

## Reported, no line

Their error minus the error of M, in units of the reference. Positive: M is better.

| Against | metrla | chengdu | shenzhen |
|---|---|---|---|
| `short` - M(64), Chronos-2 | 0.203 (0.093) | 0.554 (0.519) | 0.438 (0.399) |
| `week` - M(64), Chronos-2 | -0.148 (-0.177) | -0.151 (-0.165) | -0.206 (-0.233) |
| `short` - M(64), TiRex-2-g | 0.155 (0.046) | 0.461 (0.432) | 0.340 (0.309) |
| `week` - M(64), TiRex-2-g | -0.208 (-0.243) | -0.154 (-0.168) | -0.201 (-0.227) |
| Chronos-2 M(64) - TiRex-2-g M(64) | 0.003 (-0.012) | -0.006 (-0.014) | -0.010 (-0.019) |
| Chronos-2 M(16) - TiRex-2-g M(16) | -0.014 (-0.036) | -0.006 (-0.014) | -0.010 (-0.019) |
