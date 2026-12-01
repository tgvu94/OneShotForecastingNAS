"""fmteacher: the windows of the published split that get a soft target, and the soft targets as one file
(Survey/experiments/fmteacher-plan.md, step D3).

    python -m pilot.fmteacher_soft rows --dataset metrla --stride 3 --out results/fmteacher/metrla_in12_out12/teacher
    python -m pilot.fmteacher_soft join --out results/fmteacher/metrla_in12_out12/teacher

The published split of BasicTS: the last 20 % of the rows are the test part, the 10 % before them the validation part, the
rest the training part; a window is 12 history rows and 12 target rows inside one part.  Window i of a part has its first
target row at (first row of the part) + 12 + i.
  rows   writes rows_train.npy (every STRIDE-th training window whose first target row is at or after one day of rows) and
         rows_val.npy (every validation window): the first target rows that pilot.fmroute chronos --rows-file reads
  join   after the teacher pass: soft_<part>.npy [windows, 12, sensors] float32 is the stored median forecast, and
         index_<part>.npy [windows of the part] int32 gives the position of a window in soft_<part>.npy, or -1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pilot.fmroute import CITY, HORIZON, load_raw

HISTORY = 12


def parts(n: int) -> dict:
    val_len, test_len = int(n * 0.1), int(n * 0.2)
    train_len = n - val_len - test_len
    return {"train": (0, train_len), "val": (train_len, val_len), "test": (train_len + val_len, test_len)}


def first_target_rows(n: int, part: str) -> np.ndarray:
    start, length = parts(n)[part]
    return start + HISTORY + np.arange(length - HISTORY - HORIZON + 1)


def cmd_rows(args) -> int:
    n = len(load_raw(args.dataset))
    day = 24 * 60 // CITY[args.dataset]["step_min"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = {"dataset": args.dataset, "rows": int(n), "stride": args.stride, "first_row_with_a_soft_target": int(day)}
    for part in ("train", "val"):
        rows = first_target_rows(n, part)
        keep = rows[(rows >= day)][::args.stride] if part == "train" else rows
        np.save(out / f"rows_{part}.npy", keep)
        info[part] = {"windows_of_the_part": int(len(rows)), "windows_with_a_soft_target": int(len(keep)),
                      "first_target_rows": [int(rows[0]), int(rows[-1])]}
    (out / "rows.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    return 0


def cmd_join(args) -> int:
    out = Path(args.out)
    info = json.loads((out / "rows.json").read_text())
    n = info["rows"]
    for part in ("train", "val"):
        keep = np.load(out / f"rows_{part}.npy")
        soft = np.load(out / f"forecast_{part}.npy")                    # [windows, 12, sensors], the median of Chronos-2
        assert soft.shape[0] == len(keep) and soft.shape[1] == HORIZON, (soft.shape, len(keep))
        rows = first_target_rows(n, part)
        index = np.full(len(rows), -1, dtype=np.int32)
        index[keep - rows[0]] = np.arange(len(keep), dtype=np.int32)
        np.save(out / f"soft_{part}.npy", soft.astype(np.float32))
        np.save(out / f"index_{part}.npy", index)
        print(f"{part}: {len(keep)} of {len(rows)} windows have a soft target; finite share {np.isfinite(soft).mean():.4f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rows"); p.add_argument("--dataset", required=True); p.add_argument("--stride", type=int, default=3)
    p.add_argument("--out", required=True)
    p = sub.add_parser("join"); p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"rows": cmd_rows, "join": cmd_join}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
