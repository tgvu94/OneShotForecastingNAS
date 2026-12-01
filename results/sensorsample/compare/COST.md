# Cost of one full training of STID at LargeST CA

Source: `pilot/submit.sh largestid results/sensorsample/ca_in12_out12 ca` on Trillium, job `trillium 1459764`, one whole H100, fork commit `86b8e9e`, BasicTS commit `9a10e45`, torch 2.14.1. Dataset: `pilot/sensorsample_data.py --from-flow`, sha1 of `data.dat` `711b24e08834b5862150db169f1e856876d4eb9a`. Config: `pilot/basicts_stid_large.py` (the stock `baselines/STID/CA.py`, 100 epochs, 12 steps in, 12 steps out, seed 0).

Lines of the job log:

```
start host trig0032 dataset CA basicts 9a10e45 torch 2.14.1
run CA full seed 0 wall 7776 s peak_gpu_mib 8315
cost checkpoints/STID_large/CA/full_s0 {"train_seconds": 5282.2, "val_seconds": 802.4, "test_seconds": 1648.6} passes {"train": 100, "val": 100, "test": 101}
best test_metrics.json overall MAE 18.290518463029457 MAPE 0.136318997460092 RMSE 31.825847783542258; horizon_3 MAE 15.493292839444761; horizon_6 MAE 18.43780815459293; horizon_12 MAE 22.356848472098704
```

| Quantity | Seconds | GPU-hours |
|---|---|---|
| Training passes, 100 | 5282.2 | 1.47 |
| Validation passes, 100 | 802.4 | 0.22 |
| Test passes, 101 | 1648.6 | 0.46 |
| Sum of the three | 7733.2 | 2.15 |
| Wall time of the run | 7776 | 2.16 |

One training pass: minimum 49.70 s, median 52.29 s, maximum 58.63 s. Peak GPU memory: 8,315 MiB. Scheduler record: COMPLETED, elapsed 02:09:50.

Test MAE of the best validation checkpoint, all 12 steps: 18.29. Published STID at CA: 18.41 (`wu2025ragc`, Table III). One seed.
