# fmroute: the selector per sensor and target window on the validation split of the published protocol

Masked MAE in mph, mean of the 12 steps, every valid target of the second half of the validation windows.  Every fit reads the
first half; the settings of the selector are chosen on the second half, so its rows are optimistic.  A value is the mean ± the
standard deviation (ddof = 1) over the 3 seeds of STID.  The oracle reads the labels of the scored windows.

## metrla

Validation windows: 3404; fit: the first 1690; scored: the last 1702.  Weight per city of the fit part, per seed: [0.65, 0.65, 0.7].  Recent errors: {'windows': 12, 'power': 2}.  Trees: {'iterations': 200, 'base': 0.3, 'slope': 0.02}.

| Row | MAE | Against the mean of the two forecasts |
|---|---|---|
| stid | 2.9638 ± 0.0045 | -0.42 % |
| chronos2 | 3.1394 ± 0.0000 | +5.48 % |
| better single model | 3.1394 ± 0.0000 | +5.48 % |
| mean of the two forecasts | 2.9764 ± 0.0021 | +0.00 % |
| one weight per city | 3.0144 ± 0.0072 | +1.28 % |
| weights from recent errors | 2.9803 ± 0.0023 | +0.13 % |
| one weight per sensor | 3.0168 ± 0.0020 | +1.36 % |
| selector, trees | 2.9449 ± 0.0026 | -1.06 % |
| selector, trees, hard choice | 2.9916 ± 0.0005 | +0.51 % |
| selector, linear | 3.0070 ± 0.0054 | +1.03 % |
| oracle per target (upper bound) | 2.4437 ± 0.0038 | -17.90 % |

Chosen form: selector, trees.  Below each row that the line reads: {'mean of the two forecasts': True, 'one weight per city': True, 'weights from recent errors': True}.  **Gate met at this city.**

## pemsbay

Validation windows: 5188; fit: the first 2582; scored: the last 2594.  Weight per city of the fit part, per seed: [0.35, 0.35, 0.35].  Recent errors: {'windows': 288, 'power': 4}.  Trees: {'iterations': 100, 'base': 0.6, 'slope': 0.5}.

| Row | MAE | Against the mean of the two forecasts |
|---|---|---|
| stid | 1.6376 ± 0.0019 | +2.96 % |
| chronos2 | 1.6556 ± 0.0000 | +4.09 % |
| better single model | 1.6376 ± 0.0019 | +2.96 % |
| mean of the two forecasts | 1.5906 ± 0.0005 | +0.00 % |
| one weight per city | 1.5921 ± 0.0006 | +0.10 % |
| weights from recent errors | 1.5844 ± 0.0008 | -0.39 % |
| one weight per sensor | 1.5853 ± 0.0007 | -0.33 % |
| selector, trees | 1.5703 ± 0.0004 | -1.28 % |
| selector, trees, hard choice | 1.5832 ± 0.0024 | -0.47 % |
| selector, linear | 1.5766 ± 0.0014 | -0.88 % |
| oracle per target (upper bound) | 1.2780 ± 0.0006 | -19.65 % |

Chosen form: selector, trees.  Below each row that the line reads: {'mean of the two forecasts': True, 'one weight per city': True, 'weights from recent errors': True}.  **Gate met at this city.**

**The gate is met at every city.**
