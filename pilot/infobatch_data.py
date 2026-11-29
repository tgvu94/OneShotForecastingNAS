"""The files of LargeST SD in the form that the LargeST loader reads, and the checks of them (infobatch-plan.md, Section 3.1).

    python -m pilot.infobatch_data --write      # write the files, then check them
    python -m pilot.infobatch_data              # check the files that exist

Files under $NAS_DATA_ROOT/largest_sd (the layout of data/sd of the LargeST repository):
  2019/his.npz        data [35040, 716, 3] float32 (flow standardised, time of day, day of week / 7), mean, std
  2019/idx_train.npy, idx_val.npy, idx_test.npy     the frame of the last input step of each window, split 0.6 / 0.2 / 0.2
  sd_rn_adj.npy       the rows and columns of the 716 sensors of district 11 in the road-network matrix of all of California
  SHA1.txt            a sha1 of each file

Rules, from the notebooks and from data/generate_data_for_training.py of LargeST (commit b7c6ff5): a 15-minute value is the
mean of the valid 5-minute values, rounded to an integer; an absent value is 0; the scaler is the mean and the deviation of
the flow before the first validation window.  pilot.compactst_data.load_source gives the mean without the rounding.

Check: the baseline "Historical Last" of LargeST (the last input value for every horizon) on the test windows, with the
metric and the batches of the LargeST trainer (the last part batch of 64 is dropped; the metrics are the mean over the 12
horizons).  Published row at SD: MAE 60.79, RMSE 87.40, MAPE 41.88 % ([liu2023largest], Table 2).
"""
import argparse, hashlib, json, os
from pathlib import Path

import numpy as np

COUNTS = {"sensors": 716, "frames": 35040, "train": 21010, "val": 7003, "test": 7004}
PUBLISHED_HL = {"mae": 60.79, "rmse": 87.40, "mape": 41.88}
SEQ, HOR, BS = 12, 12, 64


def out_dir() -> Path:
    return Path(os.environ["NAS_DATA_ROOT"]) / "largest_sd"


def sha1(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def write():
    import pandas as pd
    from pilot.compactst_data import load_source
    x, _ = load_source("sd")                                        # [T, N], the mean of the valid 5-minute values, absent = 0
    x = np.round(x.astype(np.float64))                              # resample('15T').mean().round(0).fillna(0)
    T, N = x.shape
    stamps = pd.date_range(pd.Timestamp(year=2019, month=1, day=1), periods=T, freq="15min")
    tod = ((stamps.values - stamps.values.astype("datetime64[D]")) / np.timedelta64(1, "D"))
    dow = stamps.dayofweek.values / 7
    data = np.stack([x, np.repeat(tod[:, None], N, 1), np.repeat(dow[:, None], N, 1)], -1)
    idx = np.arange(SEQ - 1, T - HOR)
    n_train, n_val = round(len(idx) * 0.6), round(len(idx) * 0.2)
    parts = {"train": idx[:n_train], "val": idx[n_train:n_train + n_val], "test": idx[n_train + n_val:]}
    head = data[:parts["val"][0] - SEQ, :, 0]
    mean, std = head.mean(), head.std()
    data[..., 0] = (data[..., 0] - mean) / std
    d = out_dir() / "2019"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "his.npz", data=data.astype(np.float32), mean=mean, std=std)
    for k, v in parts.items():
        np.save(d / f"idx_{k}.npy", v)
    root = Path(os.environ["NAS_DATA_ROOT"]) / "LargeST"
    meta = pd.read_csv(root / "ca_meta.csv")
    keep = np.flatnonzero((meta["District"] == 11).to_numpy())
    A = np.load(root / "adjacency.npy", mmap_mode="r")
    np.save(out_dir() / "sd_rn_adj.npy", np.ascontiguousarray(A[np.ix_(keep, keep)]))
    files = [d / "his.npz", d / "idx_train.npy", d / "idx_val.npy", d / "idx_test.npy", out_dir() / "sd_rn_adj.npy"]
    (out_dir() / "SHA1.txt").write_text("".join(f"{sha1(f)}  {f.relative_to(out_dir())}\n" for f in files))
    print(f"wrote {out_dir()}: mean {mean:.4f} std {std:.4f}")


def historical_last(data, idx, mean, std):
    """The metrics of the LargeST trainer for the last input value, on the full batches of 64 of `idx`."""
    idx = idx[:len(idx) // BS * BS]
    flow = data[..., 0].astype(np.float64) * std + mean
    mae, rmse, mape = [], [], []
    low = min(flow[idx[:, None] + np.arange(1, HOR + 1)].min(), 1e9)
    null = low if low < 1 else 0.0
    for h in range(1, HOR + 1):
        y, p = flow[idx + h], flow[idx]
        m = (y != null)
        w = m / m.mean()
        e = p - y
        mae.append((np.abs(e) * w).mean()); rmse.append(np.sqrt((e ** 2 * w).mean()))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(m, np.abs(e) / np.where(m, y, 1), 0)
        mape.append((r * w).mean() * 100)
    return {"mae": float(np.mean(mae)), "rmse": float(np.mean(rmse)), "mape": float(np.mean(mape)), "windows": int(len(idx))}


def check():
    d = out_dir() / "2019"
    z = np.load(d / "his.npz")
    data, mean, std = z["data"], float(z["mean"]), float(z["std"])
    idx = {k: np.load(d / f"idx_{k}.npy") for k in ("train", "val", "test")}
    A = np.load(out_dir() / "sd_rn_adj.npy")
    got = {"sensors": data.shape[1], "frames": data.shape[0], **{k: len(v) for k, v in idx.items()}}
    hl = historical_last(data, idx["test"], mean, std)
    raw = data[..., 0].astype(np.float64) * std + mean
    out = {"counts": got, "counts_expected": COUNTS, "counts_ok": got == COUNTS, "adjacency_shape": list(A.shape),
           "adjacency_edges": int((A > 0).sum()), "adjacency_diagonal": float(np.abs(np.diag(A)).max()),
           "mean": mean, "std": std, "zero_share": float((np.abs(raw) < 0.5).mean()),
           "historical_last": hl, "historical_last_published": PUBLISHED_HL,
           "historical_last_mae_difference_percent": 100 * (hl["mae"] / PUBLISHED_HL["mae"] - 1),
           "sha1": (out_dir() / "SHA1.txt").read_text().split("\n")[:-1]}
    print(json.dumps(out, indent=1))
    return 0 if out["counts_ok"] and abs(out["historical_last_mae_difference_percent"]) < 1 else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    if args.write:
        write()
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
