# fmroute: the neural selector on the validation split of the published protocol

Masked MAE in mph, mean of the 12 steps, every valid target.  The selector is fit on the training part (out-of-fold forecasts of
STID).  Its form, epoch and shift are chosen on the first half of the validation windows; the table scores the second half, where
nothing is fit or chosen.  The other rows are those of SELECT_GATE.md (fit on the first half; the settings of the selector with
trees are chosen on the second half, so that row is optimistic).  A value is the mean ± the standard deviation (ddof = 1) over 3 seeds.

## metrla

| Row | MAE, second half | Against the mean of the two forecasts |
|---|---|---|
| stid | 2.9638 ± 0.0045 | -0.42 % |
| chronos2 | 3.1394 ± 0.0000 | +5.48 % |
| mean of the two forecasts | 2.9764 ± 0.0021 | +0.00 % |
| one weight per city | 3.0144 ± 0.0072 | +1.28 % |
| weights from recent errors | 2.9803 ± 0.0023 | +0.13 % |
| one weight per sensor | 3.0168 ± 0.0020 | +1.36 % |
| selector, trees | 2.9449 ± 0.0026 | -1.06 % |
| oracle per target (upper bound) | 2.4437 ± 0.0038 | -17.90 % |
| neural selector, one (epoch 1, shift +1.00; first half 2.7526) | 2.9770 ± 0.0213 | +0.02 % |
| neural selector, one_pool (epoch 40, shift +1.00; first half 2.7492) | 2.9424 ± 0.0105 | -1.14 % |
| neural selector, step (epoch 36, shift +1.00; first half 2.7479) | 2.9576 ± 0.0082 | -0.63 % |
| neural selector, step_pool (epoch 29, shift +1.00; first half 2.7388) | 2.9460 ± 0.0071 | -1.02 % |

Chosen form: step_pool.  Fit windows: 7867.  Below each row that the gate reads: {'mean of the two forecasts': True, 'one weight per city': True, 'weights from recent errors': True}.  **Gate met at this city.**
Seconds of one training of the selector, per form (3 seeds): one 28; one_pool 28; step 38; step_pool 39.

## pemsbay

| Row | MAE, second half | Against the mean of the two forecasts |
|---|---|---|
| stid | 1.6376 ± 0.0019 | +2.96 % |
| chronos2 | 1.6556 ± 0.0000 | +4.09 % |
| mean of the two forecasts | 1.5906 ± 0.0005 | +0.00 % |
| one weight per city | 1.5921 ± 0.0006 | +0.10 % |
| weights from recent errors | 1.5844 ± 0.0008 | -0.39 % |
| one weight per sensor | 1.5853 ± 0.0007 | -0.33 % |
| selector, trees | 1.5703 ± 0.0004 | -1.28 % |
| oracle per target (upper bound) | 1.2780 ± 0.0006 | -19.65 % |
| neural selector, one (epoch 31, shift +0.00; first half 1.4531) | 1.5609 ± 0.0008 | -1.86 % |
| neural selector, one_pool (epoch 32, shift +0.00; first half 1.4516) | 1.5595 ± 0.0004 | -1.96 % |
| neural selector, step (epoch 36, shift +0.25; first half 1.4515) | 1.5598 ± 0.0025 | -1.94 % |
| neural selector, step_pool (epoch 40, shift -0.25; first half 1.4493) | 1.5562 ± 0.0014 | -2.16 % |

Chosen form: step_pool.  Fit windows: 12031.  Below each row that the gate reads: {'mean of the two forecasts': True, 'one weight per city': True, 'weights from recent errors': True}.  **Gate met at this city.**
Seconds of one training of the selector, per form (3 seeds): one 62; one_pool 64; step 88; step_pool 90.

**The gate is met at every city.**
