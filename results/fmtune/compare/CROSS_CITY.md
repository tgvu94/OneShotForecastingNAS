# fmtune: Chronos-2 fine-tuned on other cities

Masked MAE, mean of the 12 steps, on every 6th common test window (METR-LA: every 12th), mean ± the standard deviation (ddof = 1) over 3 seeds.
T*: STID on the full training part.  Z: Chronos-2, zero-shot.  F: Chronos-2 fine-tuned on five other cities.  A budget of b days holds the context:
Z reads the largest of 7, 14 and 28 days that b holds, F and the fused arm the largest of 7 and 14.  Recent: the blend with STID on b days at 12 and
at 288 input steps, weights from recent errors.  K(b): the lowest of Z and F alone and of their four blends.

## pems04

T* = 17.9889 ± 0.0264 (all windows 17.9864).  Z with 7 days on all windows: 18.5449.

| Context, days | Z | Against T* | F | Against T* | F against Z |
|---|---|---|---|---|---|
| 7 | 18.5297 | +3.01 % | 17.5849 ± 0.0424 | -2.25 % | -5.10 % |
| 14 | 18.0003 | +0.06 % | 17.2158 ± 0.0271 | -4.30 % | -4.36 % |
| 28 | 17.9711 | -0.10 % | | | |

| Days | Recent, Z | Against T* | Recent, F | Against T* | K(b) | Fused | Against T* | K(b) minus fused, in sigma* |
|---|---|---|---|---|---|---|---|---|
| 7 | 18.7531 ± 0.0418 | +4.25 % | 17.7858 ± 0.0540 | -1.13 % | 17.5849 (F alone) | | | |
| 14 | 17.9313 ± 0.0057 | -0.32 % | 17.4167 ± 0.0168 | -3.18 % | 17.2158 (F alone) | | | |
| 21 | 17.6901 ± 0.0063 | -1.66 % | 17.2765 ± 0.0112 | -3.96 % | 17.2153 (F recent2) | | | |
| 28 | 17.5808 ± 0.0042 | -2.27 % | 17.2252 ± 0.0159 | -4.25 % | 17.1365 (F recent2) | | | |

First budget at or below T*: 14 days with Z, 7 days with F.

## pems08

T* = 13.4947 ± 0.0027 (all windows 13.4983).  Z with 7 days on all windows: 14.5944.

| Context, days | Z | Against T* | F | Against T* | F against Z |
|---|---|---|---|---|---|
| 7 | 14.6097 | +8.26 % | 13.5128 ± 0.0317 | +0.13 % | -7.51 % |
| 14 | 13.4234 | -0.53 % | 12.5488 ± 0.0097 | -7.01 % | -6.52 % |
| 28 | 13.3751 | -0.89 % | | | |

| Days | Recent, Z | Against T* | Recent, F | Against T* | K(b) | Fused | Against T* | K(b) minus fused, in sigma* |
|---|---|---|---|---|---|---|---|---|
| 7 | 14.3464 ± 0.0650 | +6.31 % | 13.6145 ± 0.0437 | +0.89 % | 13.5128 (F alone) | | | |
| 14 | 13.2598 ± 0.0005 | -1.74 % | 12.6510 ± 0.0112 | -6.25 % | 12.5488 (F alone) | | | |
| 21 | 13.1219 ± 0.0046 | -2.76 % | 12.5916 ± 0.0073 | -6.69 % | 12.5260 (F recent2) | | | |
| 28 | 13.0184 ± 0.0044 | -3.53 % | 12.5533 ± 0.0089 | -6.98 % | 12.4993 (F recent2) | | | |

First budget at or below T*: 14 days with Z, 14 days with F.

## metrla

T* = 3.1293 ± 0.0018 (all windows 3.1278).  Z with 7 days on all windows: 3.2189.

| Context, days | Z | Against T* | F | Against T* | F against Z |
|---|---|---|---|---|---|
| 7 | 3.2306 | +3.24 % | 3.1246 ± 0.0040 | -0.15 % | -3.28 % |
| 14 | 3.1752 | +1.47 % | 3.0882 ± 0.0052 | -1.31 % | -2.74 % |
| 28 | 3.1706 | +1.32 % | | | |

| Days | Recent, Z | Against T* | Recent, F | Against T* | K(b) | Fused | Against T* | K(b) minus fused, in sigma* |
|---|---|---|---|---|---|---|---|---|
| 7 | 3.3207 ± 0.0127 | +6.12 % | 3.2266 ± 0.0068 | +3.11 % | 3.1246 (F alone) | | | |
| 14 | 3.2261 ± 0.0030 | +3.09 % | 3.1619 ± 0.0023 | +1.04 % | 3.0882 (F alone) | | | |
| 30 | 3.1608 ± 0.0021 | +1.01 % | 3.1144 ± 0.0024 | -0.48 % | 3.0882 (F alone) | | | |
| 45 | 3.1419 ± 0.0065 | +0.40 % | 3.0977 ± 0.0028 | -1.01 % | 3.0779 (F recent2) | | | |

First budget at or below T*: None days with Z, 7 days with F.

## pemsbay

T* = 1.5281 ± 0.0027 (all windows 1.5321).  Z with 7 days on all windows: 1.5698.

| Context, days | Z | Against T* | F | Against T* | F against Z |
|---|---|---|---|---|---|
| 7 | 1.5621 | +2.23 % | 1.4913 ± 0.0042 | -2.41 % | -4.53 % |
| 14 | 1.5070 | -1.38 % | 1.4456 ± 0.0040 | -5.40 % | -4.08 % |
| 28 | 1.4997 | -1.85 % | | | |

| Days | Recent, Z | Against T* | Recent, F | Against T* | K(b) | Fused | Against T* | K(b) minus fused, in sigma* |
|---|---|---|---|---|---|---|---|---|
| 7 | 1.6018 ± 0.0016 | +4.83 % | 1.5215 ± 0.0024 | -0.43 % | 1.4913 (F alone) | | | |
| 14 | 1.5367 ± 0.0006 | +0.56 % | 1.4767 ± 0.0014 | -3.36 % | 1.4456 (F alone) | | | |
| 30 | 1.5164 ± 0.0005 | -0.76 % | 1.4710 ± 0.0014 | -3.74 % | 1.4456 (F alone) | | | |
| 45 | 1.5061 ± 0.0003 | -1.44 % | 1.4645 ± 0.0017 | -4.16 % | 1.4456 (F alone) | | | |

First budget at or below T*: 14 days with Z, 7 days with F.

## Lines

- Line A (F below Z with 14 days of context by more than two standard deviations of F): 4 of 4 cities ['pems04', 'pems08', 'metrla', 'pemsbay']; needs 3.
- Line B (F reaches T* at a smaller budget than Z, of at most one half of the training part): 3 of 4 cities ['pems04', 'metrla', 'pemsbay']; needs 2.
- Line C (the fused arm at or below T* at such a budget, and below K(b) by more than 2 sigma*): not run, its gate is not met.
