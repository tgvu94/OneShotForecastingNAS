"""Forecasts of a stored BasicTS run of STID on a part of the published split (Survey/experiments/fmroute-plan.md, Section 10).

    cd $NAS_ROOT/BasicTS && python $NAS_ROOT/OneShotForecastingNAS/pilot/basicts_forecast.py --datasets METR-LA PEMS-BAY \
        --out $NAS_ROOT/OneShotForecastingNAS/results/fmroute

No GPU and no runner of BasicTS: the stock config of baselines/STID (history of 12 steps, split 0.7 / 0.1 / 0.2, one z-score
of channel 0 from the first 70 % of the rows), the checkpoint STID_best_val_MAE.pt of checkpoints/STID_ablation/<DATASET>/full_s<seed>.
Writes <out>/<city>_in12_out12/stid/forecast_<part>_seed<seed>.npy [windows of the part, 12, sensors] float32, raw unit.
Window i of a part has its first target row at (first row of the part) + 12 + i, as pilot.fmteacher_soft has it.
Checks, per run: the forecast of the test part against the stored test_results/predictions.npy of the run, and the masked MAE
of the validation part against the best val/MAE of the training log.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch

sys.path = [os.getcwd()] + [p for p in sys.path if os.path.realpath(p or ".") != os.path.dirname(os.path.realpath(__file__))]   # pilot/baselines.py hides the package of BasicTS
from baselines.STID.arch import STID  # noqa: E402

CITY = {"METR-LA": "metrla", "PEMS-BAY": "pemsbay"}
H = 12


def run(ds: str, seed: int, out: str) -> dict:
    shape = tuple(json.load(open(f"datasets/{ds}/desc.json"))["shape"])
    data = np.memmap(f"datasets/{ds}/data.dat", dtype="float32", mode="r", shape=shape)
    n, N = shape[0], shape[1]
    val_len, test_len = int(n * 0.1), int(n * 0.2)
    train_len = n - val_len - test_len
    tr = np.asarray(data[: int(n * 0.7), :, 0])
    mean, std = float(tr.mean()), float(tr.std())
    folder = sorted(glob.glob(f"checkpoints/STID_ablation/{ds}/full_s{seed}/*/"))[-1]
    model = STID(num_nodes=N, input_len=H, input_dim=3, embed_dim=32, output_len=H, num_layer=3, if_node=True, node_dim=32,
                 if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32, time_of_day_size=288, day_of_week_size=7)
    state = torch.load(os.path.join(folder, "STID_best_val_MAE.pt"), map_location="cpu")
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.eval()
    info = {"dataset": ds, "seed": seed, "run": folder, "best_epoch": state.get("epoch") if isinstance(state, dict) else None}
    for part, (start, length) in {"val": (train_len, val_len), "test": (train_len + val_len, test_len)}.items():
        seg = torch.from_numpy(np.array(data[start:start + length, :, :3]))
        seg[..., 0] = (seg[..., 0] - mean) / std
        w = length - 2 * H + 1
        pred = np.empty((w, H, N), dtype=np.float32)
        with torch.no_grad():
            for a in range(0, w, 256):
                idx = torch.arange(a, min(a + 256, w))
                hist = seg[idx[:, None] + torch.arange(H)[None]]                 # [B, 12, N, 3]
                fut = seg[idx[:, None] + H + torch.arange(H)[None]].clone()
                fut[..., 0] = 0.0                                                # the runner hands no label to the model
                p = model(history_data=hist, future_data=fut, batch_seen=None, epoch=None, train=False)
                pred[a:a + len(idx)] = (p[..., 0] * std + mean).numpy()
        y = np.asarray(data[start:start + length, :, 0])[(np.arange(w)[:, None] + H + np.arange(H)[None])]
        v = y != 0
        info[f"{part}_windows"] = int(w)
        info[f"{part}_mae"] = float(np.abs(pred.astype(np.float64) - y)[v].mean())
        if part == "test":
            f = glob.glob(os.path.join(folder, "test_results", "predictions.npy"))
            if f:
                stored = np.memmap(f[0], dtype=np.float32, mode="r", shape=(w, H, N, 1))[..., 0]
                info["test_max_gap_to_the_stored_forecast"] = float(np.abs(np.asarray(stored) - pred).max())
        else:
            logs = sorted(glob.glob(os.path.join(folder, "training_log*.log")))
            vals = [float(x) for x in re.findall(r"val/MAE: ([0-9.]+)", open(logs[-1]).read())]
            info["val_mae_best_of_the_log"] = min(vals)
        d = os.path.join(out, f"{CITY[ds]}_in12_out12", "stid")
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, f"forecast_{part}_seed{seed}.npy"), pred)
    json.dump(info, open(os.path.join(d, f"forecast_seed{seed}.json"), "w"), indent=2)
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", required=True, choices=sorted(CITY))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    for ds in args.datasets:
        for s in args.seeds:
            print(json.dumps(run(ds, s, args.out)))
