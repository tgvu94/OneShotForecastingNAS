# largestsd: the neural gate on the windows that choose

The last 1357 validation windows; the gate is fit on the first 5520 validation windows (row all) or on their last 2 or 4 weeks; mean of 3 forecast seeds and 3 gate seeds, at the epoch with the highest gain kept at 0.25 (each row is at its best epoch, so each row is optimistic).  Chosen: form cell, 28 epochs.

| fit windows | form | best epoch | gain kept at 0.10 | at 0.25 | at 0.50 |
|---|---|---|---|---|---|
| all | cell | 28 | 0.714 | 1.075 | 1.339 |
| all | cell_pool | 28 | 0.620 | 0.955 | 1.237 |
| last_2_weeks | cell | 30 | 0.665 | 1.046 | 1.362 |
| last_4_weeks | cell | 30 | 0.770 | 1.179 | 1.487 |
