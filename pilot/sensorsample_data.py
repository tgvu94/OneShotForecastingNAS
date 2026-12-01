"""LargeST CA in the dataset form of BasicTS (Survey/experiments/sensorsample-plan.md, step C1).

    python -m pilot.sensorsample_data --write     # write $NAS_ROOT/BasicTS/datasets/CA, then check it
    python -m pilot.sensorsample_data             # check the folder that exists
    python -m pilot.sensorsample_data --export-flow F.npz     # the flow channel alone, for a copy to another cluster
    python -m pilot.sensorsample_data --from-flow F.npz       # write the folder from that file (the same bytes of data.dat)

Source: $NAS_DATA_ROOT/LargeST/2019.h5 and ca_meta.csv, every sensor (8,600).  Rules of the LargeST notebooks, as in
pilot.infobatch_data: a 15-minute value is the mean of the valid 5-minute values, rounded to an integer; an absent value is 0.
Output, as scripts/data_preparation/CA/generate_training_data.py of BasicTS (commit 9a10e45) writes it:
  data.dat    float32 [35040, 8600, 3]: flow, time of day in [0, 1), day of week / 7
  desc.json   the shape and the regular settings (12 steps in, 12 out, split 0.6 / 0.2 / 0.2, null value 0)
No adjacency matrix is written: STID does not read one.  The check prints the shape, the share of zeros, and the masked MAE of
the last input value on the test windows at every fourth window.
"""
import argparse, json, os
from pathlib import Path

import numpy as np

SETTINGS = {"INPUT_LEN": 12, "OUTPUT_LEN": 12, "TRAIN_VAL_TEST_RATIO": [0.6, 0.2, 0.2], "NORM_EACH_CHANNEL": False,
            "RESCALE": True, "METRICS": ["MAE", "RMSE", "MAPE"], "NULL_VAL": 0.0}


def out_dir() -> Path:
    return Path(os.environ["NAS_ROOT"]) / "BasicTS" / "datasets" / "CA"


def write():
    import h5py, pandas as pd
    src = Path(os.environ["NAS_DATA_ROOT"]) / "LargeST"
    meta = pd.read_csv(src / "ca_meta.csv")
    out_dir().mkdir(parents=True, exist_ok=True)
    with h5py.File(src / "2019.h5", "r") as f:
        g = f[list(f.keys())[0]]
        assert [s.decode() for s in g["axis0"][:]] == [str(i) for i in meta["ID"]], "sensor order of 2019.h5 differs from ca_meta.csv"
        v = g["block0_values"]
        T5, N = v.shape[0] - v.shape[0] % 3, v.shape[1]
        T = T5 // 3
        fp = np.memmap(out_dir() / "data.dat", dtype="float32", mode="w+", shape=(T, N, 3))
        step = 3 * 2880                                              # 30 days of 5-minute rows per read
        for s in range(0, T5, step):
            blk = v[s:min(s + step, T5)].astype(np.float64).reshape(-1, 3, N)
            ok = np.isfinite(blk)
            cnt = ok.sum(1)
            fp[s // 3:s // 3 + len(blk), :, 0] = np.round(np.where(cnt > 0, np.where(ok, blk, 0).sum(1) / np.maximum(cnt, 1), 0))
        _finish(fp, T, N)


def _finish(fp, T, N):
    import pandas as pd
    stamps = pd.date_range(pd.Timestamp(year=2019, month=1, day=1), periods=T, freq="15min")
    fp[:, :, 1] = ((stamps.values - stamps.values.astype("datetime64[D]")) / np.timedelta64(1, "D"))[:, None]
    fp[:, :, 2] = (stamps.dayofweek.values / 7)[:, None]
    fp.flush()
    desc = {"name": "CA", "domain": "traffic flow", "shape": [T, N, 3], "num_time_steps": T, "num_nodes": N, "num_features": 3,
            "feature_description": ["traffic flow", "time of day", "day of week"], "has_graph": False,
            "frequency (minutes)": 15, "regular_settings": SETTINGS}
    (out_dir() / "desc.json").write_text(json.dumps(desc, indent=4))
    print(f"wrote {out_dir()}")


def export_flow(path):
    """The flow channel alone, as integers in a compressed file: the small form for a copy to another cluster."""
    T, N, C = json.loads((out_dir() / "desc.json").read_text())["shape"]
    x = np.memmap(out_dir() / "data.dat", dtype="float32", mode="r", shape=(T, N, C))
    flow = np.asarray(x[:, :, 0])
    assert np.array_equal(flow, np.round(flow)) and flow.min() >= 0 and flow.max() < 2 ** 16, (float(flow.min()), float(flow.max()))
    np.savez_compressed(path, flow=flow.astype(np.uint16))
    print(f"wrote {path}: max {int(flow.max())}")


def from_flow(path):
    flow = np.load(path)["flow"]
    T, N = flow.shape
    out_dir().mkdir(parents=True, exist_ok=True)
    fp = np.memmap(out_dir() / "data.dat", dtype="float32", mode="w+", shape=(T, N, 3))
    fp[:, :, 0] = flow
    _finish(fp, T, N)


def sha1():
    import hashlib
    h = hashlib.sha1()
    with open(out_dir() / "data.dat", "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def check():
    desc = json.loads((out_dir() / "desc.json").read_text())
    T, N, C = desc["shape"]
    assert (T, N, C) == (35040, 8600, 3), desc["shape"]
    x = np.memmap(out_dir() / "data.dat", dtype="float32", mode="r", shape=(T, N, C))
    first = int(T * 0.8)
    rows = np.arange(first + 12, T - 11, 4)                         # first target row of every fourth test window
    err = cnt = 0.0
    for r in rows:
        y = np.asarray(x[r:r + 12, :, 0], dtype=np.float64)
        m = y != 0
        err += np.abs(y - np.asarray(x[r - 1, :, 0], dtype=np.float64)[None])[m].sum()
        cnt += m.sum()
    zero = float((np.asarray(x[::96, :, 0]) == 0).mean())
    print(json.dumps({"shape": [T, N, C], "share_of_zeros_at_midnight_rows": round(zero, 4),
                      "time_of_day_max": float(x[:96, 0, 1].max()), "day_of_week_values": sorted(set(np.round(x[::96, 0, 2], 4).tolist())),
                      "masked_mae_of_the_last_input_value_test": round(err / cnt, 3), "windows": len(rows)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--export-flow", default=None, help="write the flow channel of the folder that exists to this .npz file")
    ap.add_argument("--from-flow", default=None, help="write the folder from a file of --export-flow")
    args = ap.parse_args()
    if args.write:
        write()
    if args.from_flow:
        from_flow(args.from_flow)
    if args.export_flow:
        export_flow(args.export_flow)
    check()
    print("sha1 of data.dat", sha1())
