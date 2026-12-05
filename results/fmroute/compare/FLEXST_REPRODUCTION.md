# FlexST, reproduction with its released code

Upstream commit `1d682c0` with one fix in `utils/dataloader.py` (a comma that the release does not have).  No weights are
released, so the pre-training ran here: 10 of the 12 datasets of the paper (the two metro sets are not public), 100 epochs,
seed 1234, look-back 12, horizon 12.  Cluster: Fir, the H100 3g.40gb slice.  Root: `results/fmroute/flexst_in12_out12`.
Weights: sha1 `8fc3ec6d0f2f833c5d5adef30a54ca0547955b80`.  MAE is the masked MAE of the release at horizon 12.

| Test | City | Split | Ours | Paper | Difference |
|---|---|---|---|---|---|
| No fit | PEMS04 | 60/20/20 | 24.796 | 24.68 | +0.47 % |
| No fit | PEMS08 | 60/20/20 | 20.277 | 20.00 | +1.39 % |
| No fit | PEMS08 | few-shot split, 7 days | 20.340 | 20.05 | +1.45 % |
| Fit on 7 days | PEMS08 | few-shot split, 7 days | 18.142 | 18.23 | -0.48 % |

Every difference is inside the line of 5 %.  One seed.

## Cost of each step

| Step | Job | Seconds | Note |
|---|---|---|---|
| Pre-training, 100 epochs | 8643759 | 13,806 | about 137 s for an epoch with its validation; best validation loss at epoch 87 |
| Pre-training, 1 epoch | 8642664 | 256 | 83 s before the training starts; no fit after it: PEMS04 25.048, PEMS08 20.114 |
| Test with no fit at PEMS08 | 8661671 | 72 | 67 s before the model is loaded |
| Fit on 7 days at PEMS08, 30 epochs, and its test | 8661972 | 40 | about 1 s for an epoch; best validation loss at epoch 24 |
