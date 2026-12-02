# fmroute: the selector per sensor and target window on the common test windows

Masked MAE in mph, mean of the 12 steps.  Every fitted row is fit on every validation window of the published split with the
settings of the gate; no row reads a test label, but the recent errors, which use labels older than the forecast.  A value is
the mean ± the standard deviation (ddof = 1) over the 3 seeds of STID.  sigma_seed is that of the row stid.

## metrla

Common test windows: 6748.  Form: selector, trees.  sigma_seed: 0.0049.

| Row | every valid target | free | transition | congested |
|---|---|---|---|---|
| stid | 3.1254 ± 0.0049 | 1.4044 ± 0.0049 | 5.6457 ± 0.0166 | 5.0135 ± 0.1048 |
| chronos2 | 3.2189 ± 0.0000 | 1.4498 ± 0.0000 | 5.8643 ± 0.0000 | 4.3574 ± 0.0000 |
| mean of the two forecasts | 3.0870 ± 0.0022 | 1.4017 ± 0.0026 | 5.5861 ± 0.0082 | 4.5303 ± 0.0485 |
| one weight per city | 3.0829 ± 0.0025 | 1.3996 ± 0.0029 | 5.5763 ± 0.0091 | 4.5658 ± 0.0539 |
| one weight per sensor | 3.0842 ± 0.0029 | 1.4014 ± 0.0034 | 5.5738 ± 0.0087 | 4.6137 ± 0.0616 |
| weights from recent errors | 3.0912 ± 0.0022 | 1.3990 ± 0.0023 | 5.5997 ± 0.0082 | 4.5075 ± 0.0347 |
| selector | 3.0766 ± 0.0035 | 1.3931 ± 0.0035 | 5.5645 ± 0.0121 | 4.6840 ± 0.0770 |
| oracle per target (upper bound) | 2.5316 ± 0.0026 | nan ± nan | nan ± nan | nan ± nan |

| Baseline that the line reads | Baseline minus selector | In sigma_seed | In % | Below by more than 2 sigma_seed |
|---|---|---|---|---|
| mean of the two forecasts | +0.0103 | +2.1 | +0.33 | True |
| one weight per city | +0.0062 | +1.3 | +0.20 | False |
| weights from recent errors | +0.0146 | +3.0 | +0.47 | True |

Share of the room between the mean of the two forecasts and the oracle per target: 1.9 %.

## pemsbay

Common test windows: 10317.  Form: selector, trees.  sigma_seed: 0.0011.

| Row | every valid target | free | transition | congested |
|---|---|---|---|---|
| stid | 1.5654 ± 0.0011 | 0.9154 ± 0.0009 | 5.2260 ± 0.0083 | 3.4170 ± 0.1500 |
| chronos2 | 1.5698 ± 0.0000 | 0.8751 ± 0.0000 | 5.4889 ± 0.0000 | 3.4464 ± 0.0000 |
| mean of the two forecasts | 1.5092 ± 0.0008 | 0.8652 ± 0.0005 | 5.1397 ± 0.0027 | 3.2802 ± 0.0878 |
| one weight per city | 1.5107 ± 0.0008 | 0.8707 ± 0.0005 | 5.1188 ± 0.0035 | 3.2813 ± 0.1031 |
| one weight per sensor | 1.5083 ± 0.0008 | 0.8715 ± 0.0007 | 5.1029 ± 0.0044 | 3.1832 ± 0.1071 |
| weights from recent errors | 1.4999 ± 0.0009 | 0.8596 ± 0.0006 | 5.1151 ± 0.0027 | 3.1733 ± 0.0860 |
| selector | 1.4977 ± 0.0020 | 0.8663 ± 0.0015 | 5.0567 ± 0.0021 | 3.2496 ± 0.0954 |
| oracle per target (upper bound) | 1.2040 ± 0.0011 | nan ± nan | nan ± nan | nan ± nan |

| Baseline that the line reads | Baseline minus selector | In sigma_seed | In % | Below by more than 2 sigma_seed |
|---|---|---|---|---|
| mean of the two forecasts | +0.0115 | +10.2 | +0.76 | True |
| one weight per city | +0.0131 | +11.6 | +0.86 | True |
| weights from recent errors | +0.0022 | +2.0 | +0.15 | False |

Share of the room between the mean of the two forecasts and the oracle per target: 3.8 %.

**Line: between the lines.**
