# fmroute: STID with 288 input steps as the bar and as the trained side of the blend

Masked MAE, mean of the 12 steps, on the common test windows, mean ± the standard deviation (ddof = 1) over 3 seeds.  T12 and T288:
STID with 12 or 288 input steps on the full training part.  T*: the one with the lower mean validation MAE.  A budget reads the
first b days of the record.  L(b): the input length with the lower mean early-stop MAE at that budget.  P*(b): the better plain
blend of Chronos-2 (zero-shot) and STID with L(b) steps.

## pems04

Common test windows: 3292.  L* = 288 steps.  T* = 17.9864, sigma* = 0.0281.

| Row with no budget | Validation MAE | Test MAE | Against T* |
|---|---|---|---|
| T12 | 18.5373 ± 0.0186 | 18.3609 ± 0.0221 | +2.08 % |
| T288 | 18.2717 ± 0.0031 | 17.9864 ± 0.0281 | +0.00 % |
| Chronos-2, zero-shot | | 18.5449 | +3.11 % |

| Days | Early-stop MAE, 12 / 288 | L(b) | STID, 12 | STID, 288 | Mean blend, 12 | Mean blend, 288 | Weight blend, 12 | Weight blend, 288 (weights of Chronos-2) | Oracle per target, L(b) | P*(b) | P*(b) against T* | At or below T* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 21.5835 / 19.8106 | 288 | 23.4444 ± 0.3660 | 23.3863 ± 0.2904 | 19.8517 ± 0.0872 | 19.8113 ± 0.1040 | 18.5390 ± 0.0184 | 18.5916 ± 0.0731 (0.85, 0.80, 0.85) | 15.1788 | 18.5916 | +3.36 % | False |
| 14 | 19.1226 / 19.4320 | 12 | 19.8211 ± 0.0302 | 20.0644 ± 0.0593 | 18.4041 ± 0.0067 | 18.5058 ± 0.0228 | 18.5732 ± 0.0037 | 18.5972 ± 0.0263 (0.45, 0.45, 0.45) | 14.7402 | 18.4041 | +2.32 % | False |
| 21 | 17.7747 / 18.1100 | 12 | 19.0645 ± 0.0548 | 18.6291 ± 0.0282 | 18.1196 ± 0.0178 | 17.9474 ± 0.0160 | 18.2632 ± 0.0261 | 17.9580 ± 0.0154 (0.45, 0.45, 0.45) | 14.6503 | 18.1196 | +0.74 % | False |
| 28 | 18.6882 / 18.5527 | 288 | 18.7467 ± 0.0379 | 18.3050 ± 0.0220 | 17.9955 ± 0.0100 | 17.8446 ± 0.0076 | 18.0845 ± 0.0166 | 17.8856 ± 0.0057 (0.30, 0.30, 0.30) | 14.6457 | 17.8446 | -0.79 % | True |

| Stored selector with STID of 12 steps, days | MAE | Against T12 | Against T* | At or below T* |
|---|---|---|---|---|
| 21 | 18.0305 ± 0.0584 | -1.80 % | +0.24 % | False |
| 28 | 17.8865 ± 0.0129 | -2.58 % | -0.56 % | True |

Smallest budget at which P*(b) reaches T*: 28.  Line B at 28 days: -0.79 %, continue.
Checks: {'K1': True, 'K2': True, 'largest gap of K2': 0.000767721262899812, 'K3': True, 'T288_on_all_test_windows': '18.0651 ± 0.0273'}

## pems08

Common test windows: 3465.  L* = 288 steps.  T* = 13.4983, sigma* = 0.0047.

| Row with no budget | Validation MAE | Test MAE | Against T* |
|---|---|---|---|
| T12 | 14.4126 ± 0.0273 | 14.1446 ± 0.0279 | +4.79 % |
| T288 | 14.0276 ± 0.0225 | 13.4983 ± 0.0047 | +0.00 % |
| Chronos-2, zero-shot | | 14.5944 | +8.12 % |

| Days | Early-stop MAE, 12 / 288 | L(b) | STID, 12 | STID, 288 | Mean blend, 12 | Mean blend, 288 | Weight blend, 12 | Weight blend, 288 (weights of Chronos-2) | Oracle per target, L(b) | P*(b) | P*(b) against T* | At or below T* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 19.2359 / 19.1680 | 288 | 18.9296 ± 0.4484 | 18.1833 ± 0.1302 | 15.6635 ± 0.1618 | 15.3745 ± 0.0588 | 14.5777 ± 0.0290 | 14.5473 ± 0.0050 (0.95, 0.95, 0.95) | 11.4520 | 14.5473 | +7.77 % | False |
| 14 | 16.1396 / 16.2030 | 12 | 16.2406 ± 0.0200 | 15.1039 ± 0.0763 | 14.6159 ± 0.0115 | 14.1198 ± 0.0367 | 14.3505 ± 0.0080 | 14.1337 ± 0.0346 (0.75, 0.70, 0.70) | 11.1111 | 14.3505 | +6.31 % | False |
| 21 | 14.8448 / 14.5991 | 288 | 15.7603 ± 0.0223 | 14.4932 ± 0.0146 | 14.4346 ± 0.0048 | 13.9001 ± 0.0070 | 14.4346 ± 0.0048 | 13.9062 ± 0.0059 (0.45, 0.40, 0.45) | 10.9642 | 13.9001 | +2.98 % | False |
| 28 | 14.8711 / 14.8608 | 288 | 15.0933 ± 0.0498 | 14.1201 ± 0.0211 | 14.1633 ± 0.0174 | 13.7541 ± 0.0075 | 14.3819 ± 0.0289 | 13.7482 ± 0.0114 (0.30, 0.30, 0.30) | 10.8927 | 13.7482 | +1.85 % | False |

| Stored selector with STID of 12 steps, days | MAE | Against T12 | Against T* | At or below T* |
|---|---|---|---|---|
| 14 | 14.0865 ± 0.0551 | -0.41 % | +4.36 % | False |
| 21 | 13.9048 ± 0.0616 | -1.70 % | +3.01 % | False |
| 28 | 13.8459 ± 0.0407 | -2.11 % | +2.58 % | False |

Smallest budget at which P*(b) reaches T*: none.  Line B at 28 days: +1.85 %, continue.
Checks: {'K1': True, 'K2': True, 'largest gap of K2': 0.0006600311816455928, 'K3': True, 'T288_on_all_test_windows': '13.5699 ± 0.0060'}

## metrla

Common test windows: 6748.  L* = 12 steps.  T* = 3.1278, sigma* = 0.0030.

| Row with no budget | Validation MAE | Test MAE | Against T* |
|---|---|---|---|
| T12 | 2.9223 ± 0.0047 | 3.1278 ± 0.0030 | +0.00 % |
| T288 | 3.0104 ± 0.0096 | 3.1963 ± 0.0210 | +2.19 % |
| Chronos-2, zero-shot | | 3.2189 | +2.91 % |

| Days | Early-stop MAE, 12 / 288 | L(b) | STID, 12 | STID, 288 | Mean blend, 12 | Mean blend, 288 | Weight blend, 12 | Weight blend, 288 (weights of Chronos-2) | Oracle per target, L(b) | P*(b) | P*(b) against T* | At or below T* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 4.0711 / 4.5222 | 12 | 3.8006 ± 0.0324 | 4.0439 ± 0.0459 | 3.3720 ± 0.0260 | 3.4466 ± 0.0140 | 3.2189 ± 0.0000 | 3.2189 ± 0.0000 (1.00, 1.00, 1.00) | 2.6174 | 3.2189 | +2.91 % | False |
| 14 | 3.3899 / 3.5836 | 12 | 3.5684 ± 0.0143 | 3.7420 ± 0.0206 | 3.2582 ± 0.0013 | 3.3141 ± 0.0077 | 3.2220 ± 0.0067 | 3.2106 ± 0.0077 (0.75, 0.80, 0.75) | 2.5362 | 3.2220 | +3.01 % | False |
| 30 | 3.2824 / 3.4449 | 12 | 3.3383 ± 0.0261 | 3.4648 ± 0.0170 | 3.1618 ± 0.0067 | 3.2146 ± 0.0017 | 3.1637 ± 0.0037 | 3.1854 ± 0.0029 (0.65, 0.65, 0.65) | 2.5187 | 3.1618 | +1.09 % | False |
| 45 | 3.2825 / 3.4584 | 12 | 3.2554 ± 0.0226 | 3.4122 ± 0.0122 | 3.1431 ± 0.0066 | 3.1990 ± 0.0077 | 3.1505 ± 0.0089 | 3.1777 ± 0.0022 (0.65, 0.70, 0.60) | 2.5561 | 3.1431 | +0.49 % | False |

| Stored selector with STID of 12 steps, days | MAE | Against T12 | Against T* | At or below T* |
|---|---|---|---|---|
| 30 | 3.1387 ± 0.0057 | +0.35 % | +0.35 % | False |
| 45 | 3.1113 ± 0.0040 | -0.53 % | -0.53 % | True |

Smallest budget at which P*(b) reaches T*: none.  Line B at 45 days: +0.49 %, continue.
Checks: {'K1': True, 'K2': True, 'largest gap of K2': 0.00017497425735335526}

## pemsbay

Common test windows: 10317.  L* = 288 steps.  T* = 1.5321, sigma* = 0.0027.

| Row with no budget | Validation MAE | Test MAE | Against T* |
|---|---|---|---|
| T12 | 1.5796 ± 0.0021 | 1.5672 ± 0.0040 | +2.29 % |
| T288 | 1.5489 ± 0.0012 | 1.5321 ± 0.0027 | +0.00 % |
| Chronos-2, zero-shot | | 1.5698 | +2.46 % |

| Days | Early-stop MAE, 12 / 288 | L(b) | STID, 12 | STID, 288 | Mean blend, 12 | Mean blend, 288 | Weight blend, 12 | Weight blend, 288 (weights of Chronos-2) | Oracle per target, L(b) | P*(b) | P*(b) against T* | At or below T* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 1.5215 / 1.8242 | 12 | 2.0356 ± 0.0316 | 2.0703 ± 0.0392 | 1.7132 ± 0.0150 | 1.7297 ± 0.0163 | 1.5806 ± 0.0023 | 1.5705 ± 0.0012 (1.00, 0.95, 1.00) | 1.2761 | 1.5806 | +3.16 % | False |
| 14 | 1.6407 / 1.6588 | 12 | 1.8629 ± 0.0299 | 1.8617 ± 0.0036 | 1.6248 ± 0.0058 | 1.6308 ± 0.0019 | 1.5902 ± 0.0089 | 1.5816 ± 0.0017 (0.70, 0.70, 0.70) | 1.2395 | 1.5902 | +3.79 % | False |
| 30 | 1.5075 / 1.5122 | 12 | 1.7629 ± 0.0015 | 1.7785 ± 0.0051 | 1.5857 ± 0.0009 | 1.5923 ± 0.0013 | 1.5761 ± 0.0008 | 1.5790 ± 0.0037 (0.60, 0.55, 0.55) | 1.2230 | 1.5761 | +2.87 % | False |
| 45 | 1.5199 / 1.5472 | 12 | 1.7281 ± 0.0050 | 1.7070 ± 0.0065 | 1.5690 ± 0.0001 | 1.5654 ± 0.0012 | 1.6146 ± 0.0015 | 1.5861 ± 0.0056 (0.35, 0.40, 0.40) | 1.2126 | 1.5690 | +2.41 % | False |

| Stored selector with STID of 12 steps, days | MAE | Against T12 | Against T* | At or below T* |
|---|---|---|---|---|
| 30 | 1.5596 ± 0.0092 | -0.49 % | +1.80 % | False |
| 45 | 1.5602 ± 0.0016 | -0.45 % | +1.83 % | False |

Smallest budget at which P*(b) reaches T*: none.  Line B at 45 days: +2.41 %, no.
Checks: {'K1': True, 'K2': True, 'largest gap of K2': 0.00011222025692769755}

**Line B: continue (3 of 4 cities at most 2 % above T* at the largest budget).**
