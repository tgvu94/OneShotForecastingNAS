# stkopt, plan Section 8: arm B (STID inside the knowledge space) and control A (meta-learning TPE)

Plain test RMSE over all targets, 60-minute slots, one step, train fit; mean over seeds.  sigma_seed of plan Section 4.

## Arm B

| City | R4 | Choice of the grid (windows) | Arm B | Arm B-T (choice of the other city) | Rank of R4 in the grid (validation) | Best test of the grid | Grid GPU-hours | Line B |
|---|---|---|---|---|---|---|---|---|
| metrla | 10.689 (n=3) | (9, 6, 0), 480 of 480 | 10.682 (n=3) | 10.530 (n=3) | 449 | 10.258 | 0.91 | fail |
| pemsbay | 3.263 (n=3) | (11, 4, 4), 480 of 480 | 3.205 (n=3) | 3.212 (n=3) | 470 | 3.139 | 2.79 | fail |

## Control A

| City | Arm W | Control A | W - C | Read | t_pick W (s) | t_pick C (s) | Choice of C |
|---|---|---|---|---|---|---|---|
| metrla | 10.731 (n=3) | 10.993 (n=3) | -0.263 | W ahead | 23107 | 18979 | s4_i4_j074 |
| pemsbay | 3.460 (n=3) | 3.442 (n=3) | +0.018 | level | 55446 | 65032 | s4_i4_j024 |
