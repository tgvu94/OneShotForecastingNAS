# Line H at PEMS08-12: FAIL at the stop for futility

Root `results/llmsearch/pems08_h12`: seed 0 for 30 architectures of the ISTS search space; seeds 0 to 2 for the first 5 of them and for 2 hand designs. MAE in the unit of the normalised data. sigma_seed is the pooled standard deviation of the test MAE over the 3 seeds of the first 5 architectures. The stop: the lowest test MAE of seed 0 among the architectures is above the mean test MAE of the better hand design by more than 3 sigma_seed.

- sigma_seed = 0.00114
- lowest test MAE of seed 0: `ists_002210_lookup`, 0.16439
- better hand design `staeformer_trueclock`: 0.15317 (3 seeds)
- gap 0.01122 against 3 sigma_seed = 0.00341: stop
- test MAE of seed 0 over the architectures: lowest 0.16439, median 0.16585, highest 0.17011, standard deviation 0.00125

| Rank at seed 0 (test) | Record | val seed 0 | test seed 0 | seconds | params |
|---|---|---|---|---|---|
| 1 | `ists_002210_lookup` | 0.16903 | 0.16439 | 916 | 494612 |
| 2 | `ists_200102_lookup` | 0.16896 | 0.16439 | 888 | 494612 |
| 3 | `ists_010121_lookup` | 0.16946 | 0.16469 | 825 | 486356 |
| 4 | `ists_200002_lookup` | 0.16941 | 0.16471 | 879 | 502868 |
| 5 | `ists_100111_lookup` | 0.16931 | 0.16495 | 914 | 486356 |
| 6 | `ists_100211_lookup` | 0.16924 | 0.16496 | 899 | 486356 |
| 7 | `ists_201101_lookup` | 0.16968 | 0.16502 | 846 | 486356 |
| 8 | `ists_012022_lookup` | 0.16953 | 0.16510 | 902 | 486356 |
| 9 | `ists_012120_lookup` | 0.16987 | 0.16511 | 903 | 486356 |
| 10 | `ists_010202_lookup` | 0.17020 | 0.16517 | 952 | 494612 |
| 11 | `ists_001112_lookup` | 0.16998 | 0.16521 | 878 | 486356 |
| 12 | `ists_210020_lookup` | 0.16952 | 0.16527 | 953 | 494612 |
| 13 | `ists_221221_lookup` | 0.17103 | 0.16567 | 901 | 469844 |
| 14 | `ists_012021_lookup` | 0.17045 | 0.16579 | 862 | 486356 |
| 15 | `ists_201010_lookup` | 0.17024 | 0.16579 | 908 | 494612 |
| 16 | `ists_120100_lookup` | 0.17062 | 0.16591 | 878 | 494612 |
| 17 | `ists_022021_lookup` | 0.17054 | 0.16606 | 911 | 486356 |
| 18 | `ists_101200_lookup` | 0.17076 | 0.16643 | 900 | 494612 |
| 19 | `ists_111120_lookup` | 0.17135 | 0.16656 | 888 | 478100 |
| 20 | `ists_102202_lookup` | 0.17121 | 0.16656 | 948 | 486356 |
| 21 | `ists_211010_lookup` | 0.17068 | 0.16659 | 902 | 486356 |
| 22 | `ists_202012_lookup` | 0.17056 | 0.16661 | 908 | 486356 |
| 23 | `ists_120221_lookup` | 0.17107 | 0.16670 | 879 | 478100 |
| 24 | `ists_222202_lookup` | 0.17114 | 0.16690 | 928 | 478100 |
| 25 | `ists_211211_lookup` | 0.17174 | 0.16695 | 913 | 469844 |
| 26 | `ists_102111_lookup` | 0.17134 | 0.16706 | 876 | 478100 |
| 27 | `ists_212110_lookup` | 0.17135 | 0.16729 | 893 | 478100 |
| 28 | `ists_112121_lookup` | 0.17271 | 0.16775 | 903 | 469844 |
| 29 | `ists_110112_lookup` | 0.17214 | 0.16782 | 904 | 478100 |
| 30 | `ists_122220_lookup` | 0.17486 | 0.17011 | 639 | 478100 |
| hand | `staeformer_trueclock` | 0.15632 | 0.15294 | 897 | 1251108 |
| hand | `stid_trueclock` | 0.16570 | 0.16103 | 126 | 153548 |

Runs: 46, 10.71 GPU-hours of training on ['NVIDIA H100 80GB HBM3 MIG 3g.40gb']; fork commits ['29e3e95', '678c351'].
