"""FlexST on a budget of days with the split of the plan (Survey/experiments/fmroute-plan.md, Section 11.15).

    cd $NAS_ROOT/FlexST && PYTHONPATH=deps python $NAS_ROOT/OneShotForecastingNAS/pilot/flexst_budget.py \
        --city PEMS08 --days 7 --seed 0 --mode finetune --out <folder>

The released split of the few-shot modes starts its test part after 7 days plus 20 % of the record for every --num_days,
so a fit on more than 7 days reads its own test part.  This runner keeps the released model, loss, optimiser and loop
(run.py is executed with no change) and replaces three functions:
  define_oneday_dataloader  fit rows: the first four fifths of the first 288 * days rows; early-stop windows: the 12 target
                            rows are in the last fifth of the budget.  Nothing else of the city is read.
  load_oneday_test          the last 20 % of the record (the test split of the published protocol of BasicTS); window i has
                            its first target row at (first row of the part) + 12 + i, as pilot/basicts_forecast.py has it.
  Trainer.test              stores the forecast [windows, 12, sensors] float32 in the raw unit and scores the masked MAE
                            (targets with the value 0 are not valid) over the 12 steps.
--mode eval: the pre-trained weights with no fit (the days and the seed do not change the forecast).
The batches of the fit are drawn after random.seed(seed); the release draws them before its seed is set.
Writes <out>/forecast_test_<tag>.npy and <out>/score_<tag>.json, tag = nofit | days<b>_seed<s>.
"""
import argparse
import copy
import json
import os
import random
import runpy
import sys

import numpy as np
import torch

here = os.path.dirname(os.path.realpath(__file__))
sys.path = [os.getcwd()] + [p for p in sys.path if os.path.realpath(p or ".") != here]   # the modules of the release, not pilot/

p = argparse.ArgumentParser()
p.add_argument("--city", required=True)
p.add_argument("--days", type=int, default=7)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--mode", choices=["finetune", "eval"], default="finetune")
p.add_argument("--out", required=True)
p.add_argument("--check", action="store_true", help="print the rows of each part and stop before the model")
a = p.parse_args()
tag = "nofit" if a.mode == "eval" else f"days{a.days}_seed{a.seed}"
os.makedirs(a.out, exist_ok=True)

import utils.dataloader as dl  # noqa: E402
from torch.utils.data import ConcatDataset, DataLoader  # noqa: E402

H = 12
state = {}


def parts(n, scale):
    budget = int(1440 / scale) * a.days
    fit = int(budget * 0.8)
    test_start = n - int(n * 0.2)
    assert budget <= test_start, "the budget reaches the test part"
    return budget, fit, test_start


def define_oneday_dataloader(args):
    assert args.dataset_use == [a.city] and args.input_window == H
    random.seed(a.seed)
    data, adj_mx, scale, task = dl.load_dataset(a.city, args)
    budget, fit, test_start = parts(data.shape[0], scale)
    data_train, data_val = data[:fit], data[fit - H:budget]
    if fit < 2 * H + 64:
        args.batch_size = 1
    scaler = None
    if args.real_value is False:
        scaler, _, _ = dl.normalize_dataset(data_train, 1)
        data_train, data_val = data_train.copy(), data_val.copy()
        data_train[..., :1] = scaler.transform(data_train[:, :, :1])
        data_val[..., :1] = scaler.transform(data_val[:, :, :1])
    state["scaler"] = scaler
    trn = dl.TrafficDataset(a.city, data_train, args.batch_size, scale, task, input_window=H, output_window=H, eval_only=False, training=True)
    val = dl.TrafficDataset(a.city, data_val, args.batch_size, scale, task, input_window=H, output_window=H, eval_only=True)
    print(f"split {a.city} rows {data.shape[0]} budget {budget} fit rows 0..{fit} early-stop targets {fit}..{budget} "
          f"test rows {test_start}..{data.shape[0]} fit batches {len(trn)} early-stop batches {len(val)}", flush=True)
    if a.check:
        sys.exit(0)
    return (DataLoader(ConcatDataset([trn]), batch_size=1, shuffle=True), DataLoader(ConcatDataset([val]), batch_size=1, shuffle=False),
            {a.city: scaler}, {a.city: torch.FloatTensor(copy.deepcopy(adj_mx))})


def load_oneday_test(name, input_window, output_window, args):
    data, adj_mx, scale, task = dl.load_dataset(name, args)
    _, _, test_start = parts(data.shape[0], scale)
    data = data[test_start:]
    scaler = state.get("scaler")
    if scaler is not None:
        data = data.copy()
        data[..., :1] = scaler.transform(data[:, :, :1])
    ds = dl.TrafficDataset(name, data, args.batch_size, scale, task, input_window=input_window, output_window=output_window, eval_only=True)
    return DataLoader(ds, batch_size=1, shuffle=False), scaler, torch.FloatTensor(copy.deepcopy(adj_mx))


dl.define_oneday_dataloader = define_oneday_dataloader
dl.load_oneday_test = load_oneday_test

import trainer as tr  # noqa: E402


def test(model, args, scaler_dict, logger):
    model.eval()
    loader, scaler, _ = load_oneday_test(a.city, H, H, args)
    preds, ys = [], []
    with torch.no_grad():
        for _, scale, task, inputs, targets in loader:
            inputs, targets = inputs.squeeze(0).to(args.device), targets.squeeze(0).to(args.device)
            out = model(inputs, targets, a.city, scale, task)[:, :H, :, :]
            y = targets[..., :1]
            if scaler is not None:
                out, y = scaler.inverse_transform(out), scaler.inverse_transform(y)
            preds.append(out[..., 0].float().cpu().numpy())
            ys.append(y[..., 0].float().cpu().numpy())
    pred, y = np.concatenate(preds).astype(np.float32), np.concatenate(ys)
    v = y != 0
    err = np.abs(pred.astype(np.float64) - y)
    mae = float(err[v].mean())
    np.save(os.path.join(a.out, f"forecast_test_{tag}.npy"), pred)
    info = {"city": a.city, "mode": a.mode, "days": None if a.mode == "eval" else a.days, "seed": None if a.mode == "eval" else a.seed,
            "test_windows": int(pred.shape[0]), "sensors": int(pred.shape[2]), "valid_share": float(v.mean()), "mae": mae,
            "mae_per_step": [float(err[:, h][v[:, h]].mean()) for h in range(H)]}
    json.dump(info, open(os.path.join(a.out, f"score_{tag}.json"), "w"), indent=2)
    print("Dataset {}. Tag {}. Windows {}. Masked MAE of the 12 steps: {:.4f}".format(a.city, tag, pred.shape[0], mae), flush=True)


tr.Trainer.test = staticmethod(test)
tr.load_oneday_test = load_oneday_test

sys.argv = ["run.py", "--model", "FlexST", "--dataset_use", a.city, "--test_dataset_use", a.city, "--input_window", str(H),
            "--mode", a.mode, "--submode", "none", "--batch_size", "64", "--num_days", str(a.days), "--seed", str(a.seed)]
runpy.run_module("run", run_name="__main__")
