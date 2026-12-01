"""TSNN with its released layers, unchanged, at one city of the BasicTS tree (Survey/experiments/tsnn-plan.md).

The loop over the sensors and the layers is the prediction cell of the released notebook (main.ipynb, upstream commit e571771).
The windows come from the dataset class of the release, in memory; the release writes them to disk first.  The run has no
random part.  It writes <out>/<name>.json and <out>/<name>_pred.npy (the forecast of the evaluated part, [windows, steps, sensors]).

  python -m pilot.tsnn_run --up $NAS_ROOT/TSNN_release --basicts $NAS_ROOT/BasicTS --city PEMS08 --out results/tsnn/pems08_in12_out12/fit
  --part valid   forecasts the validation part in place of the test part (the bank is the training part in both cases)
  --check        windows and shapes only, on the CPU; writes nothing
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def windows(ds):
    n = len(ds)
    x = np.stack([ds[i]["inputs"] for i in range(n)]); y = np.stack([ds[i]["target"] for i in range(n)])
    return x, y


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", required=True); ap.add_argument("--basicts", required=True)
    ap.add_argument("--city", required=True, help="a folder name of BasicTS/datasets, e.g. PEMS08")
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="test", choices=("test", "valid"))
    ap.add_argument("--layers", type=int, default=10); ap.add_argument("--gamma", type=float, default=10.0)
    ap.add_argument("--beta", type=float, default=1.5); ap.add_argument("--tol", type=int, default=3)
    ap.add_argument("--period", type=int, default=288); ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve(); up = Path(a.up).resolve()
    sys.path.insert(0, str(up))                       # the release holds its own copy of the basicts package
    import torch
    import layers as UPL
    from basicts.data.simple_tsf_dataset import TimeSeriesForecastingDataset
    from basicts.metrics import masked_mae, masked_mape, masked_rmse
    from basicts.utils import get_regular_settings
    os.chdir(a.basicts)                               # the dataset class reads datasets/<NAME>/data.dat from the current folder
    name = f"layers{a.layers}_gamma{a.gamma:g}_beta{a.beta:g}_tol{a.tol}_{a.part}"
    if (out / f"{name}.json").exists() and not a.check:
        print(f"skip {name}.json"); return
    t0 = time.time()
    rs = get_regular_settings(a.city); ratio, li, lo = rs["TRAIN_VAL_TEST_RATIO"], rs["INPUT_LEN"], rs["OUTPUT_LEN"]
    tr_x, tr_y = windows(TimeSeriesForecastingDataset(a.city, ratio, "train", li, lo))
    ev_x, ev_y = windows(TimeSeriesForecastingDataset(a.city, ratio, a.part, li, lo))
    tr_tid, ev_tid = float(tr_x[0, 0, 0, 1]), float(ev_x[0, 0, 0, 1])
    tid_dif = round(((ev_tid - tr_tid + 1) % 1) * a.period)
    print(f"city {a.city} part {a.part}: train windows {tr_x.shape} evaluated windows {ev_x.shape} ratio {ratio} "
          f"null value of the dataset {rs['NULL_VAL']} offset of the time of day {tid_dif}", flush=True)
    if a.check:
        return
    t_data = time.time() - t0
    dev = torch.device("cuda"); f32 = torch.float32
    tr_inp = torch.from_numpy(tr_x[..., 0]).type(f32); tr_tar = torch.from_numpy(tr_y[..., 0]).type(f32)
    ev_inp = torch.from_numpy(ev_x[..., 0]).type(f32); ev_tar = torch.from_numpy(ev_y[..., 0]).type(f32).to(dev)
    L, n_nodes = a.layers, tr_inp.shape[2]
    pred = [torch.zeros_like(ev_tar) for _ in range(L)]
    t_build = t_pred = 0.0
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for n in range(n_nodes):
            torch.cuda.synchronize(); t1 = time.time()
            inp_seq, del_seq = [tr_inp[:, :, n].to(dev)], [tr_tar[:, :, n].to(dev)]          # the bank of each layer
            for i in range(1, L):
                if i == 1:
                    _, x, y = UPL.timewise_decouple_layer(inp_seq[0], del_seq[0], inp_seq[0], del_seq[0], tid_dif=0, tid_count=a.period,
                                                          tid_tol=a.tol, build_bank=True, gamma=a.gamma, beta=a.beta)
                else:
                    _, x, y = UPL.decouple_layer(inp_seq[i - 1], del_seq[i - 1], inp_seq[i - 1], del_seq[i - 1], True, a.batch_size, a.gamma, a.beta)
                inp_seq.append(x); del_seq.append(y)
            torch.cuda.synchronize(); t2 = time.time(); t_build += t2 - t1
            q = ev_inp[:, :, n].to(dev) + 0
            for i in range(L):
                if i == 0:
                    pred[i][:, :, n], q, _ = UPL.timewise_decouple_layer(inp_seq[i], del_seq[i], q, tid_dif=tid_dif, tid_count=a.period,
                                                                         tid_tol=a.tol, gamma=a.gamma, beta=a.beta)
                else:
                    pred[i][:, :, n], q, _ = UPL.decouple_layer(inp_seq[i], del_seq[i], q, batch_size=a.batch_size, gamma=a.gamma, beta=a.beta)
            torch.cuda.synchronize(); t_pred += time.time() - t2
            if n % 50 == 0:
                print(f"sensor {n} of {n_nodes}: construction {t_build:.0f} s prediction {t_pred:.0f} s", flush=True)
    full = torch.stack(pred).sum(dim=0)

    def scores(p, y, null):
        return {"mae": masked_mae(p, y, null).item(), "rmse": masked_rmse(p, y, null).item(), "mape": masked_mape(p, y, null).item()}

    def block(null):
        d = scores(full, ev_tar, null)
        d["step"] = {str(h): scores(full[:, h - 1], ev_tar[:, h - 1], null) for h in (3, 6, 12) if h <= lo}
        d["mae_after_layer"] = [masked_mae(torch.stack(pred)[: i + 1].sum(dim=0), ev_tar, null).item() for i in range(L)]
        return d

    rec = {"city": a.city, "part": a.part, "layers": L, "gamma": a.gamma, "beta": a.beta, "tol": a.tol, "period": a.period,
           "batch_size": a.batch_size, "nodes": n_nodes, "train_windows": int(tr_inp.shape[0]), "eval_windows": int(ev_inp.shape[0]),
           "in_steps": li, "out_steps": lo, "ratio": ratio, "tid_dif": tid_dif, "gpu": torch.cuda.get_device_name(0),
           "build_seconds": t_build, "predict_seconds": t_pred, "data_seconds": t_data,
           "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
           "zeros_in_target": float((ev_tar == 0).float().mean().item()),
           "notebook_metric": block(float("nan")),          # the released notebook: no target is left out
           "masked_metric": block(float(rs["NULL_VAL"]))}   # the mask of the BasicTS runner for this dataset
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{name}_pred.npy", full.cpu().numpy().astype(np.float32))
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
    print(f"done {name}.json: construction {t_build:.0f} s prediction {t_pred:.0f} s peak {rec['peak_gpu_gb']:.1f} GB "
          f"MAE notebook {rec['notebook_metric']['mae']:.3f} masked {rec['masked_metric']['mae']:.3f} "
          f"RMSE {rec['notebook_metric']['rmse']:.3f} / {rec['masked_metric']['rmse']:.3f} zeros {rec['zeros_in_target']:.4f}", flush=True)


if __name__ == "__main__":
    main()
