# largestsd: composite with a neural gate over (window, sensor) cells

Test split; form cell, 28 epochs, fit on every validation window, gate seed s with forecast seed s; sigma_seed of the full model 0.039.  neural_time: whole windows by the mean predicted gain.  neural_positive: every cell with a positive predicted gain, its share is measured.  Correlation of the predicted gain with the test gain of the cell: 0.224, 0.203, 0.153.

| score | share of cells | test MAE | sd of 3 seeds | gain kept | above the full model, in sigma_seed |
|---|---|---|---|---|---|
| base | 0.00 | 18.082 | 0.051 | 0.000 | 13.5 |
| full | 1.00 | 17.557 | 0.039 | 1.000 | 0.0 |
| neural | 0.10 | 17.825 | 0.029 | 0.486 | 6.9 |
| neural | 0.25 | 17.714 | 0.029 | 0.698 | 4.0 |
| neural | 0.50 | 17.625 | 0.031 | 0.869 | 1.8 |
| neural_time | 0.10 | 17.815 | 0.018 | 0.506 | 6.6 |
| neural_time | 0.25 | 17.746 | 0.030 | 0.637 | 4.8 |
| neural_time | 0.50 | 17.654 | 0.033 | 0.814 | 2.5 |
| slot | 0.10 | 17.870 | 0.032 | 0.402 | 8.1 |
| slot | 0.25 | 17.751 | 0.028 | 0.629 | 5.0 |
| slot | 0.50 | 17.642 | 0.030 | 0.837 | 2.2 |
| rnd | 0.10 | 18.029 | 0.048 | 0.100 | 12.1 |
| rnd | 0.25 | 17.951 | 0.044 | 0.249 | 10.1 |
| rnd | 0.50 | 17.821 | 0.040 | 0.498 | 6.8 |
| neural_positive | 0.76 | 17.580 | 0.037 | 0.955 | 0.6 |
