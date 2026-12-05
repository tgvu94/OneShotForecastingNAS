# largestsd: composite with a gate that is fit again for each week of the test split

Test split; form cell, 30 epochs, fit on the 4 weeks that end 24 windows before the block; sigma_seed of the full model 0.039.  refit_sample: labels of a random 10% of the cells of a test window, and the share holds the sampled cells.  refit_all_labels: the label of each cell (the module runs in each cell; no cost claim).  static: the gate of the validation split.  sample_only: the sampled cells alone.

| score | share of module calls | test MAE | sd of 3 seeds | gain kept | above the full model, in sigma_seed |
|---|---|---|---|---|---|
| base | 0.00 | 18.082 | 0.051 | 0.000 | 13.5 |
| full | 1.00 | 17.557 | 0.039 | 1.000 | 0.0 |
| refit_sample | 0.20 | 17.846 | 0.028 | 0.447 | 7.4 |
| refit_sample | 0.35 | 17.734 | 0.020 | 0.662 | 4.6 |
| refit_sample | 0.60 | 17.633 | 0.017 | 0.855 | 2.0 |
| refit_all_labels | 0.10 | 17.855 | 0.029 | 0.431 | 7.6 |
| refit_all_labels | 0.25 | 17.726 | 0.022 | 0.678 | 4.3 |
| refit_all_labels | 0.50 | 17.610 | 0.018 | 0.899 | 1.4 |
| static | 0.10 | 17.825 | 0.029 | 0.486 | 6.9 |
| static | 0.25 | 17.714 | 0.029 | 0.698 | 4.0 |
| static | 0.50 | 17.625 | 0.031 | 0.869 | 1.8 |
| sample_only | 0.10 | 18.029 | 0.049 | 0.100 | 12.1 |
