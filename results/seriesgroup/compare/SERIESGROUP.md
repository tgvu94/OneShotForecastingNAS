# seriesgroup: MAE of frozen Chronos-2 by the group that each sensor is read with

Test windows of fmroute at the stride of each root, h = 12, mean of 12 steps, raw unit, zero mask.

## metrla

| Arm | Groups | Largest group | MAE | Peak memory (GB) | Seconds per window | GPU |
|---|---|---|---|---|---|---|
| `alone` | 207 | 1 | 3.3491 | 7.994 | 1.4791 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `joint` | 1 | 207 | 3.2222 | 7.994 | 1.4667 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k8_s0` | 26 | 8 | 3.2611 | 7.994 | 1.4702 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k8_s1` | 26 | 8 | 3.2623 | 7.994 | 1.4695 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k8_s2` | 26 | 8 | 3.2632 | 7.994 | 1.4694 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `graph_k8` | 26 | 8 | 3.2480 | 7.994 | 1.4695 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `corr_k8` | 26 | 8 | 3.2461 | 7.994 | 1.4694 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `resid_k8` | 26 | 8 | 3.2482 | 7.994 | 1.4698 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k32_s0` | 7 | 32 | 3.2317 | 7.994 | 1.4685 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k32_s1` | 7 | 32 | 3.2358 | 7.994 | 1.4686 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k32_s2` | 7 | 32 | 3.2359 | 7.994 | 1.4714 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `graph_k32` | 7 | 32 | 3.2114 | 7.994 | 1.4697 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `corr_k32` | 7 | 32 | 3.2252 | 7.994 | 1.4745 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `resid_k32` | 7 | 32 | 3.2288 | 7.994 | 1.4703 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k128_s0` | 2 | 128 | 3.2228 | 7.994 | 1.469 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k128_s1` | 2 | 128 | 3.2242 | 7.994 | 1.4681 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k128_s2` | 2 | 128 | 3.2257 | 7.994 | 1.469 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `graph_k128` | 2 | 128 | 3.2122 | 7.994 | 1.4682 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `corr_k128` | 2 | 128 | 3.2199 | 7.994 | 1.4682 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `resid_k128` | 2 | 128 | 3.2211 | 7.994 | 1.4698 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |

| k | Random: mean (min to max) | Range | Rule | MAE | Gain over random | Line A | 95 % interval, first draw minus rule | Rule minus joint | Rule minus alone |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 3.2622 (3.2611 to 3.2632) | 0.0021 | graph | 3.2480 | +0.0142 | pass | +0.0033 to +0.0209 | +0.0258 | -0.1011 |
| 8 | 3.2622 (3.2611 to 3.2632) | 0.0021 | corr | 3.2461 | +0.0161 | pass | +0.0046 to +0.0248 | +0.0239 | -0.1030 |
| 8 | 3.2622 (3.2611 to 3.2632) | 0.0021 | resid | 3.2482 | +0.0140 | pass | +0.0054 to +0.0206 | +0.0260 | -0.1009 |
| 32 | 3.2345 (3.2317 to 3.2359) | 0.0041 | graph | 3.2114 | +0.0231 | pass | +0.0124 to +0.0282 | -0.0108 | -0.1377 |
| 32 | 3.2345 (3.2317 to 3.2359) | 0.0041 | corr | 3.2252 | +0.0093 | pass | -0.0001 to +0.0135 | +0.0030 | -0.1239 |
| 32 | 3.2345 (3.2317 to 3.2359) | 0.0041 | resid | 3.2288 | +0.0057 | pass | -0.0030 to +0.0092 | +0.0066 | -0.1203 |
| 128 | 3.2243 (3.2228 to 3.2257) | 0.0029 | graph | 3.2122 | +0.0121 | pass | +0.0059 to +0.0155 | -0.0100 | -0.1369 |
| 128 | 3.2243 (3.2228 to 3.2257) | 0.0029 | corr | 3.2199 | +0.0044 | pass | -0.0023 to +0.0080 | -0.0023 | -0.1292 |
| 128 | 3.2243 (3.2228 to 3.2257) | 0.0029 | resid | 3.2211 | +0.0031 | pass | -0.0025 to +0.0060 | -0.0011 | -0.1280 |

`alone` minus `joint`: +0.1269 (95 % interval over days +0.1022 to +0.1594).

| Arm | Arm minus joint | 95 % interval over days |
|---|---|---|
| `random_k8_s0` | +0.0389 | +0.0254 to +0.0542 |
| `random_k8_s1` | +0.0401 | +0.0274 to +0.0546 |
| `random_k8_s2` | +0.0410 | +0.0282 to +0.0564 |
| `graph_k8` | +0.0258 | +0.0096 to +0.0473 |
| `corr_k8` | +0.0239 | +0.0071 to +0.0454 |
| `resid_k8` | +0.0260 | +0.0130 to +0.0416 |
| `random_k32_s0` | +0.0096 | +0.0038 to +0.0153 |
| `random_k32_s1` | +0.0137 | +0.0073 to +0.0203 |
| `random_k32_s2` | +0.0137 | +0.0083 to +0.0199 |
| `graph_k32` | -0.0108 | -0.0222 to -0.0004 |
| `corr_k32` | +0.0030 | -0.0072 to +0.0131 |
| `resid_k32` | +0.0066 | -0.0009 to +0.0142 |
| `random_k128_s0` | +0.0006 | -0.0018 to +0.0025 |
| `random_k128_s1` | +0.0020 | +0.0005 to +0.0034 |
| `random_k128_s2` | +0.0036 | +0.0012 to +0.0062 |
| `graph_k128` | -0.0100 | -0.0158 to -0.0045 |
| `corr_k128` | -0.0023 | -0.0082 to +0.0036 |
| `resid_k128` | -0.0011 | -0.0056 to +0.0033 |

`joint`, MAE at steps 3, 6 and 12: 2.869, 3.244, 3.747.

## expytky

| Arm | Groups | Largest group | MAE | Peak memory (GB) | Seconds per window | GPU |
|---|---|---|---|---|---|---|
| `alone` | 1843 | 1 | 5.9069 | 6.026 | 6.9497 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `joint` | 1 | 1843 | 5.5832 | 28.202 | 4.8935 | NVIDIA A100-SXM4-40GB |
| `random_k8_s0` | 231 | 8 | 5.6944 | 6.026 | 6.8727 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k8_s1` | 231 | 8 | 5.6914 | 6.026 | 6.8697 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k8_s2` | 231 | 8 | 5.6917 | 6.026 | 6.8873 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `graph_k8` | 231 | 8 | 5.7076 | 6.026 | 6.8761 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `corr_k8` | 231 | 8 | 5.6782 | 6.026 | 6.8691 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `resid_k8` | 231 | 8 | 5.6807 | 6.026 | 6.8735 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k32_s0` | 58 | 32 | 5.6121 | 6.026 | 6.8618 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k32_s1` | 58 | 32 | 5.6114 | 6.026 | 6.8685 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k32_s2` | 58 | 32 | 5.6141 | 6.026 | 6.8587 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `graph_k32` | 58 | 32 | 5.6270 | 6.026 | 6.8604 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `corr_k32` | 58 | 32 | 5.6093 | 6.026 | 6.8603 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `resid_k32` | 58 | 32 | 5.6077 | 6.026 | 6.8638 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k128_s0` | 15 | 128 | 5.5854 | 6.026 | 6.8514 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k128_s1` | 15 | 128 | 5.5854 | 6.026 | 6.852 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `random_k128_s2` | 15 | 128 | 5.5869 | 6.026 | 6.8535 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `graph_k128` | 15 | 128 | 5.5986 | 6.026 | 6.8486 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `corr_k128` | 15 | 128 | 5.5866 | 6.026 | 6.8509 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `resid_k128` | 15 | 128 | 5.5830 | 6.026 | 6.8556 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |

| k | Random: mean (min to max) | Range | Rule | MAE | Gain over random | Line A | 95 % interval, first draw minus rule | Rule minus joint | Rule minus alone |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 5.6925 (5.6914 to 5.6944) | 0.0030 | graph | 5.7076 | -0.0151 | fail | -0.0247 to -0.0015 | +0.1244 | -0.1993 |
| 8 | 5.6925 (5.6914 to 5.6944) | 0.0030 | corr | 5.6782 | +0.0143 | pass | +0.0093 to +0.0241 | +0.0950 | -0.2287 |
| 8 | 5.6925 (5.6914 to 5.6944) | 0.0030 | resid | 5.6807 | +0.0118 | pass | +0.0052 to +0.0233 | +0.0975 | -0.2262 |
| 32 | 5.6125 (5.6114 to 5.6141) | 0.0027 | graph | 5.6270 | -0.0145 | fail | -0.0230 to -0.0062 | +0.0438 | -0.2799 |
| 32 | 5.6125 (5.6114 to 5.6141) | 0.0027 | corr | 5.6093 | +0.0033 | pass | -0.0011 to +0.0065 | +0.0260 | -0.2977 |
| 32 | 5.6125 (5.6114 to 5.6141) | 0.0027 | resid | 5.6077 | +0.0048 | pass | -0.0020 to +0.0116 | +0.0245 | -0.2992 |
| 128 | 5.5859 (5.5854 to 5.5869) | 0.0015 | graph | 5.5986 | -0.0127 | fail | -0.0212 to -0.0054 | +0.0153 | -0.3084 |
| 128 | 5.5859 (5.5854 to 5.5869) | 0.0015 | corr | 5.5866 | -0.0008 | fail | -0.0041 to +0.0017 | +0.0034 | -0.3203 |
| 128 | 5.5859 (5.5854 to 5.5869) | 0.0015 | resid | 5.5830 | +0.0028 | pass | -0.0014 to +0.0066 | -0.0002 | -0.3239 |

`alone` minus `joint`: +0.3237 (95 % interval over days +0.2232 to +0.4229).

| Arm | Arm minus joint | 95 % interval over days |
|---|---|---|
| `random_k8_s0` | +0.1111 | +0.0684 to +0.1569 |
| `random_k8_s1` | +0.1082 | +0.0665 to +0.1521 |
| `random_k8_s2` | +0.1085 | +0.0682 to +0.1517 |
| `graph_k8` | +0.1244 | +0.0773 to +0.1710 |
| `corr_k8` | +0.0950 | +0.0580 to +0.1346 |
| `resid_k8` | +0.0975 | +0.0619 to +0.1348 |
| `random_k32_s0` | +0.0289 | +0.0144 to +0.0450 |
| `random_k32_s1` | +0.0282 | +0.0134 to +0.0450 |
| `random_k32_s2` | +0.0309 | +0.0161 to +0.0474 |
| `graph_k32` | +0.0438 | +0.0229 to +0.0653 |
| `corr_k32` | +0.0260 | +0.0129 to +0.0407 |
| `resid_k32` | +0.0245 | +0.0119 to +0.0391 |
| `random_k128_s0` | +0.0022 | -0.0023 to +0.0071 |
| `random_k128_s1` | +0.0021 | -0.0025 to +0.0073 |
| `random_k128_s2` | +0.0036 | -0.0017 to +0.0094 |
| `graph_k128` | +0.0153 | +0.0047 to +0.0267 |
| `corr_k128` | +0.0034 | -0.0019 to +0.0097 |
| `resid_k128` | -0.0002 | -0.0057 to +0.0055 |

`joint`, MAE at steps 3, 6 and 12: 5.349, 5.650, 5.964.

### metrla: one group per target sensor, k = 8, 422 windows

MAE on these windows. A difference is given with its 95 % interval over days.

| Arm | MAE |
|---|---|
| `alone` | 3.3446 |
| `joint` | 3.2216 |
| `random_k8_s0` | 3.2545 |
| `random_k8_s1` | 3.2567 |
| `random_k8_s2` | 3.2543 |
| `graph_k8` | 3.2366 |
| `corr_k8` | 3.2354 |
| `resid_k8` | 3.2404 |
| `near_corr_k8` | 3.2247 |
| `near_graph_k8` | 3.2193 |
| `near_random_k8_s0` | 3.2504 |
| `near_random_k8_s1` | 3.2546 |
| `near_random_k8_s2` | 3.2536 |
| `near_resid_k8` | 3.2238 |

Random companions: mean 3.2528, range 0.0043.

| Rule | MAE | Gain over random companions | Rule minus first random draw | Rule minus its partition | Rule minus joint | Rule minus alone |
|---|---|---|---|---|---|---|
| graph | 3.2193 | +0.0336 | -0.0311 (-0.0441 to -0.0183) | -0.0173 (-0.0257 to -0.0099) | -0.0024 (-0.0238 to +0.0177) | -0.1253 (-0.1432 to -0.1068) |
| corr | 3.2247 | +0.0281 | -0.0256 (-0.0421 to -0.0085) | -0.0106 (-0.0197 to -0.0005) | +0.0031 (-0.0214 to +0.0263) | -0.1199 (-0.1349 to -0.1057) |
| resid | 3.2238 | +0.0290 | -0.0266 (-0.0424 to -0.0106) | -0.0166 (-0.0276 to -0.0048) | +0.0021 (-0.0212 to +0.0242) | -0.1208 (-0.1357 to -0.1064) |

Random companions minus random partition (first draws): -0.0042 (-0.0115 to +0.0031).

| Arm | Seconds per window | Peak memory (GB) | GPU |
|---|---|---|---|
| `near_corr_k8` | 12.2853 | 11.39 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `near_graph_k8` | 12.3257 | 11.39 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `near_random_k8_s0` | 12.2849 | 11.39 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `near_random_k8_s1` | 12.2831 | 11.39 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `near_random_k8_s2` | 12.2831 | 11.39 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `near_resid_k8` | 12.2969 | 11.39 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |

### expytky: one group per target sensor, k = 8, 159 windows

MAE on these windows. A difference is given with its 95 % interval over days.

| Arm | MAE |
|---|---|
| `alone` | 5.8629 |
| `joint` | 5.5251 |
| `random_k8_s0` | 5.6483 |
| `random_k8_s1` | 5.6451 |
| `random_k8_s2` | 5.6434 |
| `graph_k8` | 5.6631 |
| `corr_k8` | 5.6346 |
| `resid_k8` | 5.6358 |
| `near_corr_k8` | 5.6851 |
| `near_graph_k8` | 5.6457 |
| `near_random_k8_s0` | 5.6479 |
| `near_random_k8_s1` | 5.6459 |
| `near_random_k8_s2` | 5.6423 |
| `near_resid_k8` | 5.6571 |

Random companions: mean 5.6454, range 0.0056.

| Rule | MAE | Gain over random companions | Rule minus first random draw | Rule minus its partition | Rule minus joint | Rule minus alone |
|---|---|---|---|---|---|---|
| graph | 5.6457 | -0.0004 | -0.0022 (-0.0113 to +0.0055) | -0.0174 (-0.0249 to -0.0095) | +0.1206 (+0.0704 to +0.1710) | -0.2171 (-0.2936 to -0.1485) |
| corr | 5.6851 | -0.0397 | +0.0372 (+0.0087 to +0.0677) | +0.0506 (+0.0216 to +0.0843) | +0.1600 (+0.0947 to +0.2221) | -0.1777 (-0.2347 to -0.1219) |
| resid | 5.6571 | -0.0118 | +0.0092 (-0.0184 to +0.0380) | +0.0214 (-0.0045 to +0.0497) | +0.1320 (+0.0764 to +0.1850) | -0.2057 (-0.2712 to -0.1400) |

Random companions minus random partition (first draws): -0.0004 (-0.0048 to +0.0040).

| Arm | Seconds per window | Peak memory (GB) | GPU |
|---|---|---|---|
| `near_corr_k8` | 57.4237 | 6.026 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `near_graph_k8` | 57.3939 | 6.026 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `near_random_k8_s0` | 58.2046 | 6.026 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `near_random_k8_s1` | 57.4081 | 6.026 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `near_random_k8_s2` | 57.3684 | 6.026 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
| `near_resid_k8` | 57.3478 | 6.026 | NVIDIA A100-SXM4-40GB MIG 3g.20gb |
