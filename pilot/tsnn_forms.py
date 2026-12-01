"""Hand forms that add the graph neighbours to TSNN, with no trained weight (Survey/experiments/tsnn-plan.md, Part B).

The score function of the release (layers.score_calculate, upstream commit e571771) is called unchanged.  The two layers are
written again here with the key of an entry apart from its values, so that a key can hold the windows of other sensors.
The form `base` is the released TSNN; it must give the MAE of pilot.tsnn_run.

  base     no neighbour
  key      the key is the window of the sensor joined with the windows of its k nearest graph neighbours, in every layer
  bank     the bank of a sensor also holds the entries of its k nearest graph neighbours, scaled to the sensor
  res      the released layers, then one more layer with the key of `key` (k = 0: one more released layer, the control)

The k nearest neighbours of a sensor are the first k sensors in the order of hops on the graph (adj_mx.pkl, both directions),
ties by the sensor index.  One run builds the bank once and forecasts the validation part and the test part.
It writes <out>/<form>_k<k>.json.

  python -m pilot.tsnn_forms --up $NAS_ROOT/TSNN_release --basicts $NAS_ROOT/BasicTS --city PEMS08 --form key --k 2 \
      --out results/tsnn/pems08_in12_out12/forms
"""
import argparse
import json
import os
import pickle
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

from pilot.tsnn_run import windows


def nearest(adj, k):
    """The k nearest sensors of each sensor in hops, ties by index; fewer when the part of the graph is smaller."""
    n = adj.shape[0]; und = (adj != 0) | (adj.T != 0)
    out = []
    for s in range(n):
        seen, order, q = {s}, [], deque([s])
        while q and len(order) < k:
            u = q.popleft()
            for v in np.flatnonzero(und[u]):
                if v not in seen:
                    seen.add(int(v)); order.append(int(v)); q.append(int(v))
        out.append(order[:k])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", required=True); ap.add_argument("--basicts", required=True)
    ap.add_argument("--city", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--form", required=True, choices=("base", "key", "bank", "res")); ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--layers", type=int, default=10); ap.add_argument("--gamma", type=float, default=10.0)
    ap.add_argument("--beta", type=float, default=1.5); ap.add_argument("--tol", type=int, default=3)
    ap.add_argument("--period", type=int, default=288); ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-sensors", type=int, default=0, help="a smoke run on the first sensors; the name of the file says it")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve(); up = Path(a.up).resolve()
    sys.path.insert(0, str(up))
    import torch
    import layers as UPL
    from basicts.data.simple_tsf_dataset import TimeSeriesForecastingDataset
    from basicts.metrics import masked_mae, masked_mape, masked_rmse
    from basicts.utils import get_regular_settings
    os.chdir(a.basicts)
    name = f"{a.form}_k{a.k}" + (f"_first{a.max_sensors}" if a.max_sensors else "")
    if (out / f"{name}.json").exists():
        print(f"skip {name}.json"); return
    rs = get_regular_settings(a.city); ratio, li, lo = rs["TRAIN_VAL_TEST_RATIO"], rs["INPUT_LEN"], rs["OUTPUT_LEN"]
    tr_x, tr_y = windows(TimeSeriesForecastingDataset(a.city, ratio, "train", li, lo))
    dev = torch.device(a.device); f32 = torch.float32; cuda = dev.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    N = tr_x.shape[2]; S = a.max_sensors or N
    adj = np.asarray(pickle.load(open(f"datasets/{a.city}/adj_mx.pkl", "rb"), encoding="latin1"))
    nb = nearest(adj, a.k) if a.form != "base" else [[] for _ in range(N)]
    X = torch.from_numpy(tr_x[..., 0]).type(f32).to(dev); Y = torch.from_numpy(tr_y[..., 0]).type(f32).to(dev)
    parts = {}
    for p in ("valid", "test"):
        ex, ey = windows(TimeSeriesForecastingDataset(a.city, ratio, p, li, lo))
        dif = round(((float(ex[0, 0, 0, 1]) - float(tr_x[0, 0, 0, 1]) + 1) % 1) * a.period)
        parts[p] = {"q": torch.from_numpy(ex[..., 0]).type(f32).to(dev), "y": torch.from_numpy(ey[..., 0]).type(f32).to(dev), "dif": dif}
        parts[p]["pred"] = torch.zeros_like(parts[p]["y"]); parts[p]["after"] = []
    print(f"city {a.city} form {a.form} k {a.k}: train windows {tuple(X.shape)} neighbours of sensor 0 {nb[0]}", flush=True)
    f_score = UPL.mm_scaling_score(a.gamma, a.beta); P, tol, bs = a.period, a.tol, a.batch_size
    L = a.layers; total = L + 1 if a.form == "res" else L

    def sel(A, t_tr):                                   # the entries of the bank near one time of day, as the release takes them
        return torch.cat([A[(t_ + P) % P::P] for t_ in range(t_tr - tol, t_tr + tol + 1)])

    def tw(Kb, Xb, Yb, Kq, Xq, Yq, dif, build):
        """The time-wise layer.  Kb, Xb, Yb are lists over the sources of the bank (the sensor first)."""
        Xr = torch.empty_like(Xq); Yo = torch.empty(Xq.shape[0], Yb[0].shape[1], device=dev)
        for t in range(P):
            t_tr = (t + dif) % P
            kb = torch.cat([sel(k_, t_tr) for k_ in Kb]); xb = torch.cat([sel(x_, t_tr) for x_ in Xb]); yb = torch.cat([sel(y_, t_tr) for y_ in Yb])
            score = UPL.score_calculate(kb, Kq[t::P], build, f_score, False)
            Xr[t::P] = Xq[t::P] - score @ xb
            Yo[t::P] = (Yq[t::P] - score @ yb) if build else score @ yb
        return Xr, Yo

    def mean(Kb, Xb, Yb, Kq, Xq, Yq, build):
        """The layer with mean decoupling.  Kb, Xb, Yb are whole tensors."""
        xb = Xb - Xb.mean(dim=1, keepdim=True); yb = Yb - Xb.mean(dim=1, keepdim=True)
        Xr, Yo = [], []
        for i in range(0, Xq.shape[0], bs):
            xq = Xq[i:i + bs]; mq = xq.mean(dim=1, keepdim=True)
            score = UPL.score_calculate(Kb, Kq[i:i + bs], build, f_score, False)
            Xr.append(xq - score @ xb - mq)
            Yo.append(Yq[i:i + bs] - score @ yb - mq if build else score @ yb + mq)
        return torch.cat(Xr), torch.cat(Yo)

    def dm(A, on):
        return A - A.mean(dim=1, keepdim=True) if on else A

    t_build = t_pred = 0.0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for i in range(total):
            first = i == 0
            joined = a.form == "key" or (a.form == "res" and i == L)
            build = i < total - 1
            mu = X.mean(dim=(0, 1)); sd = X.std(dim=(0, 1)) + 1e-6          # per sensor, on the inputs of the bank of this layer
            Xn, Yn = (torch.empty_like(X), torch.empty_like(Y)) if build else (None, None)
            Qn = {p: torch.empty_like(d["q"]) for p, d in parts.items()}
            for n in range(S):
                sync(); t1 = time.time()
                src = [n] + (nb[n] if joined else [])

                def key(A):                                                 # [windows, steps * sources]
                    if len(src) == 1:
                        return dm(A[:, :, n], not first)
                    return torch.cat([dm(A[:, :, m], not first) / sd[m] for m in src], dim=1)

                if a.form == "bank" and nb[n]:                              # the entries of the neighbours, at the scale of the sensor
                    def to_n(A, m):
                        return (A[:, :, m] - mu[m]) * (sd[n] / sd[m]) + mu[n] if first else A[:, :, m] * (sd[n] / sd[m])
                    xs = [X[:, :, n]] + [to_n(X, m) for m in nb[n]]; ys = [Y[:, :, n]] + [to_n(Y, m) for m in nb[n]]
                else:
                    xs, ys = [X[:, :, n]], [Y[:, :, n]]
                if first:
                    kb = [key(X)] if len(xs) == 1 else xs
                else:
                    xb, yb = torch.cat(xs), torch.cat(ys); kb = key(X) if len(xs) == 1 else dm(xb, True)
                kq = key(X)
                if build:
                    if first:
                        Xn[:, :, n], Yn[:, :, n] = tw(kb, xs, ys, kq, X[:, :, n], Y[:, :, n], 0, True)
                    else:
                        Xn[:, :, n], Yn[:, :, n] = mean(kb, xb, yb, kq, X[:, :, n], Y[:, :, n], True)
                sync(); t2 = time.time(); t_build += t2 - t1
                for p, d in parts.items():
                    q = d["q"]; kq = key(q)
                    if first:
                        Qn[p][:, :, n], yp = tw(kb, xs, ys, kq, q[:, :, n], None, d["dif"], False)
                    else:
                        Qn[p][:, :, n], yp = mean(kb, xb, yb, kq, q[:, :, n], None, False)
                    d["pred"][:, :, n] += yp
                sync(); t_pred += time.time() - t2
            if build:
                X, Y = Xn, Yn
            for p, d in parts.items():
                d["q"] = Qn[p]; d["after"].append(masked_mae(d["pred"][:, :, :S], d["y"][:, :, :S], float(rs["NULL_VAL"])).item())
            print(f"layer {i + 1} of {total}: construction {t_build:.0f} s prediction {t_pred:.0f} s "
                  f"masked MAE valid {parts['valid']['after'][-1]:.4f} test {parts['test']['after'][-1]:.4f}", flush=True)

    def scores(p, y, null):
        return {"mae": masked_mae(p, y, null).item(), "rmse": masked_rmse(p, y, null).item(), "mape": masked_mape(p, y, null).item()}

    rec = {"city": a.city, "form": a.form, "k": a.k, "layers": total, "gamma": a.gamma, "beta": a.beta, "tol": a.tol, "period": P,
           "batch_size": bs, "nodes": N, "sensors_run": S, "train_windows": int(tr_x.shape[0]), "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
           "mean_neighbours": float(np.mean([len(v) for v in nb])),
           "build_seconds": t_build, "predict_seconds": t_pred, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0}
    for p, d in parts.items():
        full, y = d["pred"][:, :, :S], d["y"][:, :, :S]
        rec[p] = {"windows": int(y.shape[0]), "tid_dif": d["dif"], "notebook_metric": scores(full, y, float("nan")),
                  "masked_metric": scores(full, y, float(rs["NULL_VAL"])), "masked_mae_after_layer": d["after"],
                  "masked_step": {str(h): scores(full[:, h - 1], y[:, h - 1], float(rs["NULL_VAL"])) for h in (3, 6, 12) if h <= lo}}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
    print(f"done {name}.json: construction {t_build:.0f} s prediction {t_pred:.0f} s peak {rec['peak_gpu_gb']:.1f} GB "
          f"masked MAE valid {rec['valid']['masked_metric']['mae']:.4f} test {rec['test']['masked_metric']['mae']:.4f}", flush=True)


if __name__ == "__main__":
    main()
