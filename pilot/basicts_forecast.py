"""Forecasts of a stored BasicTS run of STID on a part of the published split (Survey/experiments/fmroute-plan.md, Section 10).

    cd $NAS_ROOT/BasicTS && python $NAS_ROOT/OneShotForecastingNAS/pilot/basicts_forecast.py --datasets METR-LA PEMS-BAY \
        --out $NAS_ROOT/OneShotForecastingNAS/results/fmroute

No GPU and no runner of BasicTS: the stock config of baselines/STID (history of 12 steps, split 0.7 / 0.1 / 0.2, one z-score
of channel 0 from the first 70 % of the rows), the checkpoint STID_best_val_MAE.pt of checkpoints/STID_ablation/<DATASET>/full_s<seed>.
Writes <out>/<city>_in12_out12/stid/forecast_<part>_seed<seed>.npy [windows of the part, 12, sensors] float32, raw unit.
Window i of a part has its first target row at (first row of the part) + 12 + i, as pilot.fmteacher_soft has it.
--folds K: forecast_train_oof.npy of the K fold models of pilot/basicts_stid_fold.py (Section 10.11 of the plan).
--budget-days B ...: forecast_test_days<B>_seed<seed>.npy and forecast_stop_days<B>_seed<seed>.npy (the early-stop windows of
the budget) of the models of pilot/basicts_stid_budget.py (Section 11 of the plan); the scaler reads the budget only.
--budget-days B ... --budget-folds K: forecast_budget_oof_days<B>.npy of the K fold models inside the budget (Section 11.9).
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


def folds(ds: str, k: int, seed: int, out: str) -> dict:
    """forecast_train_oof.npy [training windows, 12, sensors]: window i (first target row 12 + i) holds the forecast of the fold
    model that did not read its block; NaN for a window that crosses a block edge."""
    shape = tuple(json.load(open(f"datasets/{ds}/desc.json"))["shape"])
    data = np.memmap(f"datasets/{ds}/data.dat", dtype="float32", mode="r", shape=shape)
    n, N = shape[0], shape[1]
    train_len = n - int(n * 0.1) - int(n * 0.2)
    tr = np.asarray(data[: int(n * 0.7), :, 0])
    mean, std = float(tr.mean()), float(tr.std())
    seg = torch.from_numpy(np.array(data[:train_len, :, :3]))
    y_all = np.asarray(data[:train_len, :, 0])
    seg[..., 0] = (seg[..., 0] - mean) / std
    w = train_len - 2 * H + 1
    pred = np.full((w, H, N), np.nan, dtype=np.float32)
    edges = np.linspace(0, train_len, k + 1).astype(int)
    info = {"dataset": ds, "folds": k, "seed": seed, "training_windows": int(w), "blocks": []}
    for j in range(k):
        folder = sorted(glob.glob(f"checkpoints/STID_fold/{ds}/fold{j}of{k}_s{seed}/*/"))[-1]
        model = STID(num_nodes=N, input_len=H, input_dim=3, embed_dim=32, output_len=H, num_layer=3, if_node=True, node_dim=32,
                     if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32, time_of_day_size=288, day_of_week_size=7)
        state = torch.load(os.path.join(folder, "STID_best_val_MAE.pt"), map_location="cpu")
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        model.eval()
        b0, b1 = int(edges[j]), int(edges[j + 1])
        win = np.arange(b0, b1 - 2 * H + 1)                                  # every row of the window is inside the block
        with torch.no_grad():
            for a in range(0, len(win), 256):
                idx = torch.from_numpy(win[a:a + 256])
                hist = seg[idx[:, None] + torch.arange(H)[None]]
                fut = seg[idx[:, None] + H + torch.arange(H)[None]].clone()
                fut[..., 0] = 0.0
                p = model(history_data=hist, future_data=fut, batch_seen=None, epoch=None, train=False)
                pred[win[a:a + 256]] = (p[..., 0] * std + mean).numpy()
        y = y_all[win[:, None] + H + np.arange(H)[None]]
        logs = sorted(glob.glob(os.path.join(folder, "training_log*.log")))
        vals = [float(x) for x in re.findall(r"val/MAE: ([0-9.]+)", open(logs[-1]).read())]
        info["blocks"].append({"block": j, "rows": [b0, b1], "windows": int(len(win)), "epochs": len(vals), "val_mae_best_of_the_log": min(vals),
                               "mae_on_the_held_out_block": float(np.abs(pred[win].astype(np.float64) - y)[y != 0].mean())})
    d = os.path.join(out, f"{CITY[ds]}_in12_out12", "stid")
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "forecast_train_oof.npy"), pred)
    info["windows_with_a_forecast"] = int(np.isfinite(pred[:, 0, 0]).sum())
    json.dump(info, open(os.path.join(d, "forecast_train_oof.json"), "w"), indent=2)
    return info


def budget(ds: str, days: int, seed: int, out: str) -> dict:
    """The model of checkpoints/STID_budget/<ds>/days<days>_s<seed> on the test part and on the early-stop windows of its budget."""
    shape = tuple(json.load(open(f"datasets/{ds}/desc.json"))["shape"])
    data = np.memmap(f"datasets/{ds}/data.dat", dtype="float32", mode="r", shape=shape)
    n, N = shape[0], shape[1]
    val_len, test_len = int(n * 0.1), int(n * 0.2)
    rows, fit_rows = 288 * days, int(288 * days * 0.8)
    tr = np.asarray(data[:int(n * ((fit_rows + 0.5) / n)), :, 0])
    assert len(tr) == fit_rows
    mean, std = float(tr.mean()), float(tr.std())
    folder = sorted(glob.glob(f"checkpoints/STID_budget/{ds}/days{days}_s{seed}/*/"))[-1]
    model = STID(num_nodes=N, input_len=H, input_dim=3, embed_dim=32, output_len=H, num_layer=3, if_node=True, node_dim=32,
                 if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32, time_of_day_size=288, day_of_week_size=7)
    state = torch.load(os.path.join(folder, "STID_best_val_MAE.pt"), map_location="cpu")
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.eval()
    logs = sorted(glob.glob(os.path.join(folder, "training_log*.log")))
    vals = [float(x) for x in re.findall(r"val/MAE: ([0-9.]+)", open(logs[-1]).read())]
    stop = (fit_rows - H, rows - 2 * H + 1)                                  # windows whose 12 target rows are inside the last fifth
    info = {"dataset": ds, "days": days, "seed": seed, "run": folder, "rows": rows, "fit_rows": fit_rows, "scaler": [mean, std],
            "epochs": len(vals), "best_epoch": int(np.argmin(vals)) + 1, "val_mae_best_of_the_log": min(vals), "first_stop_window": stop[0]}
    d = os.path.join(out, f"{CITY[ds]}_in12_out12", "stid")
    os.makedirs(d, exist_ok=True)
    for part, start, w in (("stop", stop[0], stop[1] - stop[0]), ("test", n - test_len, test_len - 2 * H + 1)):
        seg = torch.from_numpy(np.array(data[start:start + w + 2 * H - 1, :, :3]))
        y = seg[..., 0].numpy()[np.arange(w)[:, None] + H + np.arange(H)[None]].copy()
        seg[..., 0] = (seg[..., 0] - mean) / std
        pred = np.empty((w, H, N), dtype=np.float32)
        with torch.no_grad():
            for a in range(0, w, 256):
                idx = torch.arange(a, min(a + 256, w))
                hist = seg[idx[:, None] + torch.arange(H)[None]]
                fut = seg[idx[:, None] + H + torch.arange(H)[None]].clone()
                fut[..., 0] = 0.0
                p = model(history_data=hist, future_data=fut, batch_seen=None, epoch=None, train=False)
                pred[a:a + len(idx)] = (p[..., 0] * std + mean).numpy()
        info[f"{part}_windows"] = int(w)
        info[f"{part}_mae"] = float(np.abs(pred.astype(np.float64) - y)[y != 0].mean())
        np.save(os.path.join(d, f"forecast_{part}_days{days}_seed{seed}.npy"), pred)
    json.dump(info, open(os.path.join(d, f"forecast_stop_days{days}_seed{seed}.json"), "w"), indent=2)
    return info


def budget_folds(ds: str, days: int, k: int, out: str) -> dict:
    """forecast_budget_oof_days<days>.npy [training windows, 12, sensors]: window i (first target row 12 + i) holds the forecast
    of the fold model that did not read its block of the first four fifths of the budget; NaN for every other window."""
    shape = tuple(json.load(open(f"datasets/{ds}/desc.json"))["shape"])
    data = np.memmap(f"datasets/{ds}/data.dat", dtype="float32", mode="r", shape=shape)
    n, N = shape[0], shape[1]
    train_len = n - int(n * 0.1) - int(n * 0.2)
    rows, fit_rows = 288 * days, int(288 * days * 0.8)
    tr = np.asarray(data[:fit_rows, :, 0])
    mean, std = float(tr.mean()), float(tr.std())
    seg = torch.from_numpy(np.array(data[:fit_rows, :, :3]))
    y_all = np.asarray(data[:fit_rows, :, 0])
    seg[..., 0] = (seg[..., 0] - mean) / std
    pred = np.full((train_len - 2 * H + 1, H, N), np.nan, dtype=np.float32)
    edges = np.linspace(0, fit_rows, k + 1).astype(int)
    info = {"dataset": ds, "days": days, "folds": k, "seed": 0, "rows": rows, "fit_rows": fit_rows, "blocks": []}
    for j in range(k):
        folder = sorted(glob.glob(f"checkpoints/STID_budget/{ds}/days{days}_fold{j}of{k}_s0/*/"))[-1]
        model = STID(num_nodes=N, input_len=H, input_dim=3, embed_dim=32, output_len=H, num_layer=3, if_node=True, node_dim=32,
                     if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32, time_of_day_size=288, day_of_week_size=7)
        state = torch.load(os.path.join(folder, "STID_best_val_MAE.pt"), map_location="cpu")
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        model.eval()
        b0, b1 = int(edges[j]), int(edges[j + 1])
        win = np.arange(b0, b1 - 2 * H + 1)
        with torch.no_grad():
            for a in range(0, len(win), 256):
                idx = torch.from_numpy(win[a:a + 256])
                hist = seg[idx[:, None] + torch.arange(H)[None]]
                fut = seg[idx[:, None] + H + torch.arange(H)[None]].clone()
                fut[..., 0] = 0.0
                p = model(history_data=hist, future_data=fut, batch_seen=None, epoch=None, train=False)
                pred[win[a:a + 256]] = (p[..., 0] * std + mean).numpy()
        y = y_all[win[:, None] + H + np.arange(H)[None]]
        logs = sorted(glob.glob(os.path.join(folder, "training_log*.log")))
        vals = [float(x) for x in re.findall(r"val/MAE: ([0-9.]+)", open(logs[-1]).read())]
        info["blocks"].append({"block": j, "rows": [b0, b1], "windows": int(len(win)), "epochs": len(vals), "val_mae_best_of_the_log": min(vals),
                               "mae_on_the_held_out_block": float(np.abs(pred[win].astype(np.float64) - y)[y != 0].mean())})
    d = os.path.join(out, f"{CITY[ds]}_in12_out12", "stid")
    np.save(os.path.join(d, f"forecast_budget_oof_days{days}.npy"), pred)
    info["windows_with_a_forecast"] = int(np.isfinite(pred[:, 0, 0]).sum())
    json.dump(info, open(os.path.join(d, f"forecast_budget_oof_days{days}.json"), "w"), indent=2)
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", required=True, choices=sorted(CITY))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=0, help="the out-of-fold forecasts of the training part from checkpoints/STID_fold (seed 0)")
    ap.add_argument("--budget-days", nargs="+", type=int, default=[], help="the models of checkpoints/STID_budget, per budget and seed")
    ap.add_argument("--budget-folds", type=int, default=0, help="with --budget-days: the out-of-fold forecasts of the fold models inside the budget")
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.budget_days and args.budget_folds:
        for ds in args.datasets:
            for b in args.budget_days:
                print(json.dumps(budget_folds(ds, b, args.budget_folds, args.out)))
        raise SystemExit(0)
    if args.budget_days:
        for ds in args.datasets:
            for b in args.budget_days:
                for s in args.seeds:
                    print(json.dumps(budget(ds, b, s, args.out)))
        raise SystemExit(0)
    if args.folds:
        for ds in args.datasets:
            print(json.dumps(folds(ds, args.folds, 0, args.out)))
        raise SystemExit(0)
    for ds in args.datasets:
        for s in args.seeds:
            print(json.dumps(run(ds, s, args.out)))
